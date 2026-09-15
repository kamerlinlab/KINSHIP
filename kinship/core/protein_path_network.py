"""Protein path graphs: non-covalent contacts plus covalent/peptide neighbors."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
from MDAnalysis import Universe

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.core.kinship_network import KINSHIPNetwork
from kinship.preparation.chains import chain_id_of_atom, is_missing_chain_id

PEPTIDE_CN_CUTOFF = 2.0
DISULFIDE_SG_CUTOFF = 2.5
_CYS_NAMES = {"CYS", "CYX", "CYM"}
VALID_SCORES = {"occupancy", "conservation"}
NODE_CLASSES = ("isolated", "covalent_only", "contact_only", "both")
VALID_RESIDUE_REQUIRE = {"any", "all"}


def residue_chain(residue) -> str:
    """PDB chainID only (never segid). Empty until chains are assigned."""
    return chain_id_of_atom(residue.atoms[0])


def residue_node_id(residue) -> str:
    """``NAME-NUM-CHAIN`` token matching :meth:`Endpoint.node_id`."""
    return Endpoint.from_residue(
        residue.resname,
        int(residue.resid),
        chain=residue_chain(residue),
    ).node_id()


def _usable_contact_chain(chain: str) -> str:
    value = str(chain or "").strip()
    return "" if is_missing_chain_id(value) else value


def endpoint_graph_id(
    endpoint: Endpoint,
    protein_nodes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Optional[str]:
    """Node token for a contact endpoint using assigned PDB chainIDs only.

    Blank/SYSTEM contact chains are mapped only when that residue number is
    unique in the topology (monomer). Homodimer copies are not collapsed to A.
    """
    chain = _usable_contact_chain(endpoint.chain)
    if chain:
        return Endpoint.from_residue(
            endpoint.name,
            endpoint.number,
            chain=chain,
            part=endpoint.part,
            kind=endpoint.kind,
        ).node_id()
    matches = [
        node_id
        for node_id, attrs in (protein_nodes or {}).items()
        if attrs.get("number") == int(endpoint.number)
        and str(attrs.get("name")) == str(endpoint.name)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return Endpoint.from_residue(
            endpoint.name,
            endpoint.number,
            chain="A",
            part=endpoint.part,
            kind=endpoint.kind,
        ).node_id()
    return None


def protein_residues(universe: Universe):
    """Protein residues in ``universe`` (amino-acid fallback if needed)."""
    protein = universe.select_atoms("protein")
    if len(protein) == 0:
        protein = universe.select_atoms(
            "resname ALA ARG ASN ASP CYS GLN GLU GLY HIS HID HIE HIP "
            "ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL CYX CYM"
        )
    return protein.residues


def _atom_named(residue, name: str):
    atoms = residue.atoms.select_atoms(f"name {name}")
    if len(atoms) == 0:
        return None
    return atoms[0]


def _distance(atom_a, atom_b) -> float:
    return float(np.linalg.norm(atom_a.position - atom_b.position))


def _bonded_in_topology(atom_a, atom_b, universe: Universe) -> bool:
    bonds = getattr(universe, "bonds", None)
    if bonds is None or len(bonds) == 0:
        return False
    index_a = int(atom_a.index)
    index_b = int(atom_b.index)
    for bond in bonds:
        indices = {int(atom.index) for atom in bond.atoms}
        if index_a in indices and index_b in indices:
            return True
    return False


def peptide_bonded(res_i, res_j, universe: Universe, cutoff: float = PEPTIDE_CN_CUTOFF) -> bool:
    """True if ``res_i`` C is bonded (or C–N distance ≤ cutoff) to ``res_j`` N."""
    carbon = _atom_named(res_i, "C")
    nitrogen = _atom_named(res_j, "N")
    if carbon is None or nitrogen is None:
        return False
    if _bonded_in_topology(carbon, nitrogen, universe):
        return True
    return _distance(carbon, nitrogen) <= cutoff


def disulfide_bonded(res_i, res_j, universe: Universe, cutoff: float = DISULFIDE_SG_CUTOFF) -> bool:
    if res_i.resname.upper() not in _CYS_NAMES or res_j.resname.upper() not in _CYS_NAMES:
        return False
    sg_i = _atom_named(res_i, "SG")
    sg_j = _atom_named(res_j, "SG")
    if sg_i is None or sg_j is None:
        return False
    if _bonded_in_topology(sg_i, sg_j, universe):
        return True
    return _distance(sg_i, sg_j) <= cutoff


def protein_nodes_from_universe(universe: Universe) -> Dict[str, Dict[str, Any]]:
    """Map node ids to residue attributes for every protein residue."""
    nodes: Dict[str, Dict[str, Any]] = {}
    for residue in protein_residues(universe):
        chain = residue_chain(residue)
        node_id = residue_node_id(residue)
        nodes[node_id] = {
            "name": str(residue.resname),
            "number": int(residue.resid),
            "chain": chain,
            "kind": MoleculeKind.PROTEIN.value,
        }
    return nodes


def covalent_neighbors_from_universe(
    universe: Universe,
    *,
    peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
    include_disulfides: bool = False,
    disulfide_cutoff: float = DISULFIDE_SG_CUTOFF,
) -> List[Tuple[str, str, str]]:
    """Peptide (and optional disulfide) residue pairs with a real covalent link.

    Consecutive residues on a chain are connected only when C–N is bonded or
    within ``peptide_cutoff``; chain breaks are skipped.
    """
    residues = list(protein_residues(universe))
    by_chain: Dict[str, list] = defaultdict(list)
    for residue in residues:
        by_chain[residue_chain(residue)].append(residue)

    edges: List[Tuple[str, str, str]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(first, second, covalent_type: str) -> None:
        left, right = residue_node_id(first), residue_node_id(second)
        key = tuple(sorted((left, right)))
        if left == right or key in seen:
            return
        seen.add(key)
        edges.append((key[0], key[1], covalent_type))

    for chain_residues in by_chain.values():
        chain_residues.sort(key=lambda residue: (int(residue.resid), int(residue.resindex)))
        for first, second in zip(chain_residues, chain_residues[1:]):
            if peptide_bonded(first, second, universe, cutoff=peptide_cutoff):
                _add(first, second, "peptide")

    if include_disulfides:
        for i, first in enumerate(residues):
            for second in residues[i + 1 :]:
                if disulfide_bonded(first, second, universe, cutoff=disulfide_cutoff):
                    _add(first, second, "disulfide")

    return edges


def is_protein_protein(interaction: Interaction) -> bool:
    return (
        interaction.endpoint1.kind == MoleculeKind.PROTEIN
        and interaction.endpoint2.kind == MoleculeKind.PROTEIN
        and not interaction.endpoint1.is_water
        and not interaction.endpoint2.is_water
    )


def _occupancy_for(interaction: Interaction, occupancies: Optional[Mapping[str, float]]) -> float:
    if not occupancies:
        return float(interaction.occupancy)
    return float(
        occupancies.get(
            interaction.to_string(),
            occupancies.get(interaction.key.to_token(), interaction.occupancy),
        )
    )


def _excluded_type_names(exclude_types: Optional[Iterable[Any]]) -> set[str]:
    if not exclude_types:
        return set()
    names: set[str] = set()
    for item in exclude_types:
        if isinstance(item, InteractionType):
            parsed = item
        else:
            parsed = InteractionType.from_string(str(item))
        names.add(parsed.to_string().lower())
        if parsed is InteractionType.VDW:
            names.add("other")
    return names


def filter_protein_contacts(
    interactions: Iterable[Interaction],
    min_score: float = 0.0,
    occupancies: Optional[Mapping[str, float]] = None,
    exclude_types: Optional[Iterable[Any]] = None,
) -> List[Interaction]:
    """Keep protein–protein contacts at or above ``min_score`` occupancy/conservation."""
    skipped = _excluded_type_names(exclude_types)
    kept: List[Interaction] = []
    for interaction in interactions:
        if not is_protein_protein(interaction):
            continue
        type_name = interaction.interaction_type.to_string().lower()
        if type_name in skipped or (type_name == "other" and "vdw" in skipped):
            continue
        occupancy = _occupancy_for(interaction, occupancies)
        if occupancy >= min_score:
            kept.append(replace(interaction, occupancy=occupancy, metadata=dict(interaction.metadata)))
    return kept


def occupancies_for_result(result: ContactResult) -> Dict[str, float]:
    """Map each interaction label to occupancy, including positional score columns."""
    raw = result.get_occupancies()
    mapped: Dict[str, float] = {}
    columns = list(result.scores.columns) if result.scores is not None else []
    for index, interaction in enumerate(result.interactions):
        occupancy = raw.get(interaction.to_string())
        if occupancy is None:
            occupancy = raw.get(interaction.key.to_token())
        if occupancy is None and index in raw:
            occupancy = raw[index]
        if occupancy is None and index < len(columns):
            occupancy = raw.get(columns[index])
        if occupancy is None:
            occupancy = interaction.occupancy
        mapped[interaction.to_string()] = float(occupancy)
    return mapped


def _as_interactions(
    interactions: Union[ContactResult, Sequence[Interaction], None],
) -> Tuple[List[Interaction], Optional[Mapping[str, float]]]:
    if interactions is None:
        return [], None
    if isinstance(interactions, ContactResult):
        return list(interactions.interactions), occupancies_for_result(interactions)
    return list(interactions), None


def _node_residue_number(node_id: str, data: Mapping[str, Any]) -> Optional[int]:
    if data.get("number") is not None:
        try:
            return int(data["number"])
        except (TypeError, ValueError):
            return None
    parts = str(node_id).split("-")
    if len(parts) >= 2:
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None


def resolve_residue_nodes(graph: nx.Graph, residues: Sequence[Any]) -> set[str]:
    """Map residue numbers, node ids, or (chain, number) pairs to graph nodes."""
    found: set[str] = set()
    for spec in residues:
        if spec is None:
            continue
        if isinstance(spec, str) and spec in graph:
            found.add(spec)
            continue
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            chain, number = spec
            number = int(number)
            chain = str(chain)
            for node, data in graph.nodes(data=True):
                if _node_residue_number(node, data) == number and str(data.get("chain", "")) == chain:
                    found.add(node)
            continue
        try:
            number = int(spec)
        except (TypeError, ValueError):
            continue
        for node, data in graph.nodes(data=True):
            if _node_residue_number(node, data) == number:
                found.add(node)
    return found


def shortest_path_subgraph_for_residues(
    graph: nx.Graph,
    residues: Sequence[Any],
    *,
    require: str = "any",
) -> nx.Graph:
    """Union of all-pairs unweighted geodesics that contain the seed residues.

    Every pair of nodes in the graph is considered. A shortest path is kept
    only if it contains at least one listed residue (``require='any'``) or
    every listed residue (``require='all'``). Ranking uses this union.
    """
    paths = geodesics_through_residues(graph, residues, require=require)
    subgraph = graph.__class__()
    for path in paths:
        for node in path:
            if not subgraph.has_node(node) and node in graph:
                subgraph.add_node(node, **graph.nodes[node])
        for left, right in zip(path, path[1:]):
            if graph.has_edge(left, right) and not subgraph.has_edge(left, right):
                subgraph.add_edge(left, right, **graph.edges[left, right])
    if require == "any":
        for seed in resolve_residue_nodes(graph, residues):
            if seed in graph and not subgraph.has_node(seed):
                subgraph.add_node(seed, **graph.nodes[seed])
    return subgraph


def geodesics_through_residues(
    graph: nx.Graph,
    residues: Sequence[Any],
    *,
    require: str = "any",
) -> List[List[str]]:
    """Unique shortest paths (as node lists) that contain the listed residues."""
    if require not in VALID_RESIDUE_REQUIRE:
        raise ValueError(f"require must be one of {sorted(VALID_RESIDUE_REQUIRE)}")
    seeds = resolve_residue_nodes(graph, residues)
    if not seeds:
        return []
    if require == "all":
        for spec in residues:
            if spec is None:
                continue
            if not resolve_residue_nodes(graph, [spec]):
                return []

    distances = dict(nx.all_pairs_shortest_path_length(graph))
    nodes = list(graph.nodes)
    seen: set[tuple[str, ...]] = set()
    paths: List[List[str]] = []

    def _keep(path: List[str]) -> bool:
        present = set(path)
        if require == "all":
            return seeds <= present
        return bool(present & seeds)

    def _record(path: List[str]) -> None:
        key = tuple(path)
        reversed_key = tuple(reversed(path))
        if key in seen or reversed_key in seen:
            return
        seen.add(key)
        paths.append(path)

    for index, start in enumerate(nodes):
        from_start = distances.get(start, {})
        for end in nodes[index + 1 :]:
            if end not in from_start:
                continue
            pair_length = from_start[end]
            if require == "any":
                if not any(
                    seed in from_start
                    and end in distances.get(seed, {})
                    and from_start[seed] + distances[seed][end] == pair_length
                    for seed in seeds
                ):
                    continue
            else:
                if not all(
                    seed in from_start
                    and end in distances.get(seed, {})
                    and from_start[seed] + distances[seed][end] == pair_length
                    for seed in seeds
                ):
                    continue
            for path in nx.all_shortest_paths(graph, start, end):
                nodes_on_path = list(path)
                if _keep(nodes_on_path):
                    _record(nodes_on_path)
    return paths


def shortest_path_via_node(
    graph: nx.Graph,
    node: str,
    seeds: Sequence[str],
) -> Optional[List[str]]:
    """Shortest path that visits ``node`` and connects it to the seed set.

    Prefers a walk seed → node → other seed (so a hub still shows the corridor
    through it even when a contact shortcut avoids that residue). Falls back to
    the shortest path from the node to the nearest seed.
    """
    if node not in graph:
        return None
    reachable = [
        seed for seed in seeds if seed in graph and nx.has_path(graph, node, seed)
    ]
    if not reachable:
        return None
    best: Optional[List[str]] = None
    for start in reachable:
        left = nx.shortest_path(graph, start, node)
        for end in reachable:
            if start == end:
                continue
            right = nx.shortest_path(graph, node, end)
            path = left[:-1] + right
            if best is None or len(path) < len(best) or (len(path) == len(best) and path < best):
                best = path
    if best is not None:
        return best
    nearest = min(reachable, key=lambda seed: nx.shortest_path_length(graph, node, seed))
    return nx.shortest_path(graph, node, nearest)


def shortest_path_via_edge(
    graph: nx.Graph,
    left: str,
    right: str,
    seeds: Sequence[str],
) -> Optional[List[str]]:
    """Shortest seed-connecting walk that uses the edge ``left``—``right``."""
    if not graph.has_edge(left, right):
        return None
    best: Optional[List[str]] = None
    for start_node, end_node in ((left, right), (right, left)):
        from_start = [
            seed for seed in seeds
            if seed in graph and nx.has_path(graph, seed, start_node)
        ]
        from_end = [
            seed for seed in seeds
            if seed in graph and nx.has_path(graph, end_node, seed)
        ]
        if not from_start or not from_end:
            continue
        for seed_a in from_start:
            prefix = nx.shortest_path(graph, seed_a, start_node)
            if end_node in prefix:
                continue
            for seed_b in from_end:
                suffix = nx.shortest_path(graph, end_node, seed_b)
                if start_node in suffix:
                    continue
                candidate = prefix + suffix
                if best is None or len(candidate) < len(best) or (
                    len(candidate) == len(best) and candidate < best
                ):
                    best = candidate
    if best is not None:
        return best
    return shortest_path_via_node(graph, left, seeds) or shortest_path_via_node(
        graph, right, seeds
    )


def _undirected_path_key(path: Sequence[str]) -> tuple[str, ...]:
    forward = tuple(path)
    backward = tuple(reversed(path))
    return forward if forward <= backward else backward


def paths_for_top_ranked(
    graph: nx.Graph,
    ranked: pd.DataFrame,
    seeds: Sequence[str],
    *,
    top_n: int = 10,
    exclude_seeds: bool = True,
    walk_graph: Optional[nx.Graph] = None,
) -> List[Tuple[str, List[str]]]:
    """One representative path per top degree node and top edge-betweenness edge.

    Node/edge scores come from ``graph`` (usually the seed-focused union).
    Walks are computed on ``walk_graph`` (the full residue graph by default).
    """
    walker = walk_graph if walk_graph is not None else graph
    seed_set = set(seeds)
    exclude = seed_set if exclude_seeds else set()
    chosen: List[Tuple[str, List[str]]] = []
    seen: set[tuple[str, ...]] = set()

    def _add(label: str, path: Optional[List[str]]) -> None:
        if not path or len(path) < 2:
            return
        key = _undirected_path_key(path)
        if key in seen:
            return
        seen.add(key)
        chosen.append((label, path))

    nodes = ranked
    if exclude and not nodes.empty:
        nodes = nodes[~nodes["node_id"].isin(exclude)]
    if not nodes.empty and "degree" in nodes.columns:
        for node in nodes.sort_values("degree", ascending=False)["node_id"].head(top_n):
            _add(f"degree:{node}", shortest_path_via_node(walker, node, seeds))
    if not nodes.empty and "betweenness" in nodes.columns:
        for node in nodes.sort_values("betweenness", ascending=False)["node_id"].head(top_n):
            _add(f"betweenness:{node}", shortest_path_via_node(walker, node, seeds))

    if graph.number_of_edges():
        edge_scores = nx.edge_betweenness_centrality(graph, weight=None)
        ranked_edges = sorted(edge_scores, key=edge_scores.get, reverse=True)
        added_edges = 0
        for edge in ranked_edges:
            if added_edges >= top_n:
                break
            left, right = edge[0], edge[1]
            before = len(chosen)
            _add(
                f"edge_betweenness:{left}--{right}",
                shortest_path_via_edge(walker, left, right, seeds),
            )
            if len(chosen) > before:
                added_edges += 1
    return chosen


def seed_pair_geodesics(graph: nx.Graph, residues: Sequence[Any]) -> List[List[str]]:
    """Shortest paths connecting every pair of listed seed residues."""
    seeds = sorted(resolve_residue_nodes(graph, residues))
    if len(seeds) < 2:
        return []
    seen: set[tuple[str, ...]] = set()
    paths: List[List[str]] = []
    for index, start in enumerate(seeds):
        if start not in graph:
            continue
        for end in seeds[index + 1 :]:
            if end not in graph or not nx.has_path(graph, start, end):
                continue
            for path in nx.all_shortest_paths(graph, start, end):
                key = tuple(path)
                reversed_key = tuple(reversed(path))
                if key in seen or reversed_key in seen:
                    continue
                seen.add(key)
                paths.append(list(path))
    return paths


def maximal_geodesics(paths: Sequence[Sequence[str]]) -> List[List[str]]:
    """Drop geodesics that are contiguous subpaths of a longer geodesic."""
    ordered = sorted((list(path) for path in paths), key=len, reverse=True)
    kept: List[List[str]] = []

    def _is_subpath(shorter: List[str], longer: List[str]) -> bool:
        if len(shorter) >= len(longer):
            return shorter == longer
        for sequence in (longer, list(reversed(longer))):
            for start in range(len(sequence) - len(shorter) + 1):
                if sequence[start : start + len(shorter)] == shorter:
                    return True
        return False

    for path in ordered:
        if any(_is_subpath(path, existing) for existing in kept):
            continue
        kept.append(path)
    return kept


def select_paths_for_pymol(
    paths: Sequence[Sequence[str]],
    *,
    n_paths: Optional[int] = 10,
    min_hops: int = 2,
    maximal_only: bool = False,
    seed_ids: Optional[set[str]] = None,
    endpoints: str = "any",
) -> List[List[str]]:
    """Keep a small, loadable subset of geodesics for PyMOL.

    Paths are sorted by hop count (shortest first). ``n_paths=None`` keeps every
    remaining path. ``endpoints='seeds'`` keeps only geodesics whose start and
    end are both seed residues (shortest seed-to-seed corridors).
    """
    if endpoints not in {"any", "seeds"}:
        raise ValueError("endpoints must be 'any' or 'seeds'")
    if min_hops < 1:
        raise ValueError("min_hops must be >= 1")
    if n_paths is not None and n_paths < 0:
        raise ValueError("n_paths must be >= 0 or None")

    selected = [list(path) for path in paths if len(path) >= 2]
    if endpoints == "seeds":
        if not seed_ids:
            return []
        selected = [path for path in selected if path[0] in seed_ids and path[-1] in seed_ids]
    if maximal_only:
        selected = maximal_geodesics(selected)
    selected = [path for path in selected if len(path) - 1 >= min_hops]
    selected.sort(key=lambda path: (len(path) - 1, path[0], path[-1]))
    if n_paths is not None:
        selected = selected[:n_paths]
    return selected


def _classify_from_kinds(kinds: set[str]) -> str:
    has_contact = "contact" in kinds
    has_covalent = "covalent" in kinds
    if has_contact and has_covalent:
        return "both"
    if has_contact:
        return "contact_only"
    if has_covalent:
        return "covalent_only"
    return "isolated"


class ProteinPathNetwork(KINSHIPNetwork):
    """Residue graph for paths through contacts and covalent neighbors.

    Nodes are every protein residue in a topology. Edges are filtered
    protein–protein contacts plus peptide (optionally disulfide) bonds so
    shortest paths, CPL, and betweenness can walk the chain as well as
    non-covalent interactions.
    """

    def __init__(
        self,
        name: str = "ProteinPathNetwork",
        topology: Optional[Union[str, Path]] = None,
        *,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
        disulfide_cutoff: float = DISULFIDE_SG_CUTOFF,
    ):
        super().__init__(name)
        self.topology = str(topology) if topology is not None else None
        self.include_disulfides = include_disulfides
        self.peptide_cutoff = peptide_cutoff
        self.disulfide_cutoff = disulfide_cutoff
        self._protein_nodes: Dict[str, Dict[str, Any]] = {}
        self._covalent_edges: List[Tuple[str, str, str]] = []
        if self.topology:
            self._load_topology(self.topology)

    def _load_topology(self, topology: Union[str, Path]) -> None:
        from kinship.preparation.chains import assign_chain_ids, needs_chain_assignment

        universe = Universe(str(topology))
        if needs_chain_assignment(universe):
            assign_chain_ids(universe)
        self._protein_nodes = protein_nodes_from_universe(universe)
        self._covalent_edges = covalent_neighbors_from_universe(
            universe,
            peptide_cutoff=self.peptide_cutoff,
            include_disulfides=self.include_disulfides,
            disulfide_cutoff=self.disulfide_cutoff,
        )
        self.topology = str(topology)
        self.metadata["topology"] = self.topology
        self.metadata["n_covalent_edges"] = len(self._covalent_edges)

    @classmethod
    def from_structure(
        cls,
        topology: Union[str, Path],
        interactions: Union[ContactResult, Sequence[Interaction], None] = None,
        *,
        min_occupancy: float = 0.0,
        exclude_types: Optional[Iterable[Any]] = None,
        name: Optional[str] = None,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
    ) -> "ProteinPathNetwork":
        """Build from a PDB/topology and occupancy-filtered contacts."""
        network = cls(
            name=name or Path(str(topology)).stem,
            topology=topology,
            include_disulfides=include_disulfides,
            peptide_cutoff=peptide_cutoff,
        )
        items, occupancies = _as_interactions(interactions)
        kept = filter_protein_contacts(
            items,
            min_score=min_occupancy,
            occupancies=occupancies,
            exclude_types=exclude_types,
        )
        if kept:
            source = interactions.source_file if isinstance(interactions, ContactResult) else str(topology)
            network.add_result(
                "contacts",
                ContactResult(
                    interactions=kept,
                    source_file=source or str(topology),
                    metadata={"source_id": "contacts", "min_occupancy": min_occupancy},
                ),
                replace=True,
            )
        return network

    @classmethod
    def from_kin(
        cls,
        kin,
        topology: Union[str, Path],
        *,
        min_conservation: Optional[float] = None,
        name: Optional[str] = None,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
    ) -> "ProteinPathNetwork":
        """Build from conserved KIN contacts plus covalent neighbors in ``topology``."""
        if not hasattr(kin, "find_conserved_interactions"):
            raise TypeError("from_kin requires a KINNetwork (or object with find_conserved_interactions)")
        conserved = kin.find_conserved_interactions(min_conservation)
        network = cls.from_structure(
            topology,
            conserved,
            min_occupancy=0.0,
            name=name or getattr(kin, "name", None) or Path(str(topology)).stem,
            include_disulfides=include_disulfides,
            peptide_cutoff=peptide_cutoff,
        )
        network.metadata["min_conservation"] = (
            kin.conserved_threshold if min_conservation is None else min_conservation
        )
        network.metadata["score"] = "conservation"
        return network

    @classmethod
    def from_network(
        cls,
        network: KINSHIPNetwork,
        topology: Union[str, Path],
        *,
        min_score: float = 0.0,
        score: str = "occupancy",
        name: Optional[str] = None,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
    ) -> "ProteinPathNetwork":
        """Build from a KIN or KIF network using conservation or occupancy."""
        if score not in VALID_SCORES:
            raise ValueError(f"score must be one of {sorted(VALID_SCORES)}")
        if score == "conservation" and hasattr(network, "find_conserved_interactions"):
            return cls.from_kin(
                network,
                topology,
                min_conservation=min_score,
                name=name,
                include_disulfides=include_disulfides,
                peptide_cutoff=peptide_cutoff,
            )
        occupancies = network.get_occupancies() if hasattr(network, "get_occupancies") else None
        kept = filter_protein_contacts(
            network.interactions,
            min_score=min_score,
            occupancies=occupancies,
        )
        path_network = cls.from_structure(
            topology,
            kept,
            min_occupancy=0.0,
            name=name or getattr(network, "name", None),
            include_disulfides=include_disulfides,
            peptide_cutoff=peptide_cutoff,
        )
        path_network.metadata["score"] = score
        path_network.metadata["min_score"] = min_score
        return path_network

    def get_residues(self) -> List[str]:
        if self._protein_nodes:
            return sorted(self._protein_nodes)
        return super().get_residues()

    def to_networkx(
        self,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ):
        """Undirected graph with contact and covalent residue edges.

        Args:
            residues: Optional residue numbers, node ids, or ``(chain, number)``
                pairs. When given, keep the union of all-pairs shortest paths
                that contain those residues.
            require: ``'any'`` keeps a geodesic if it contains at least one
                listed residue. ``'all'`` requires every listed residue on
                the same geodesic.
        """
        graph = nx.Graph()
        for node_id, attrs in self._protein_nodes.items():
            graph.add_node(node_id, **attrs)

        for left, right, covalent_type in self._covalent_edges:
            graph.add_edge(
                left,
                right,
                edge_kind={"covalent"},
                covalent_type=covalent_type,
                interaction_type=covalent_type,
                occupancy=1.0,
                weight=1.0,
            )

        for interaction in self.interactions:
            if not is_protein_protein(interaction):
                continue
            res1 = endpoint_graph_id(interaction.endpoint1, self._protein_nodes)
            res2 = endpoint_graph_id(interaction.endpoint2, self._protein_nodes)
            if res1 is None or res2 is None or res1 == res2:
                continue
            for node_id, endpoint in ((res1, interaction.endpoint1), (res2, interaction.endpoint2)):
                if not graph.has_node(node_id):
                    chain = node_id.rsplit("-", 1)[-1]
                    graph.add_node(
                        node_id,
                        name=endpoint.name,
                        number=endpoint.number,
                        chain=chain,
                        kind=endpoint.kind.value,
                    )
            contact_type = interaction.interaction_type.to_string()
            if graph.has_edge(res1, res2):
                data = graph[res1][res2]
                kinds = set(data.get("edge_kind", set()))
                kinds.add("contact")
                data["edge_kind"] = kinds
                data["occupancy"] = max(float(data.get("occupancy", 0.0)), float(interaction.occupancy))
                data["weight"] = data["occupancy"]
                existing = data.get("interaction_type")
                if existing and existing != contact_type and "contact" in kinds:
                    types = data.setdefault("interaction_types", {existing, contact_type})
                    if isinstance(types, set):
                        types.add(contact_type)
                elif "covalent" in kinds:
                    data["interaction_type"] = contact_type
                    data["covalent_type"] = data.get("covalent_type", existing)
                else:
                    data["interaction_type"] = contact_type
                data["distance"] = interaction.distance
            else:
                graph.add_edge(
                    res1,
                    res2,
                    edge_kind={"contact"},
                    interaction_type=contact_type,
                    distance=interaction.distance,
                    occupancy=interaction.occupancy,
                    weight=interaction.occupancy,
                )
        if residues is not None:
            graph = shortest_path_subgraph_for_residues(
                graph, residues, require=require
            )
        return graph

    def list_geodesics(
        self,
        residues: Sequence[Any],
        require: str = "any",
        *,
        maximal_only: bool = False,
    ) -> List[List[str]]:
        """All-pairs shortest paths that contain the listed residues."""
        graph = self.to_networkx()
        paths = geodesics_through_residues(graph, residues, require=require)
        if maximal_only:
            return maximal_geodesics(paths)
        return paths

    def focused_interactions(
        self,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> List[Interaction]:
        """Protein–protein contacts whose endpoints both lie on the focused paths."""
        if residues is None:
            return [item for item in self.interactions if is_protein_protein(item)]
        nodes = set(self.to_networkx(residues=residues, require=require).nodes)
        kept: List[Interaction] = []
        for interaction in self.interactions:
            if not is_protein_protein(interaction):
                continue
            res1 = endpoint_graph_id(interaction.endpoint1, self._protein_nodes)
            res2 = endpoint_graph_id(interaction.endpoint2, self._protein_nodes)
            if res1 in nodes and res2 in nodes:
                kept.append(interaction)
        return kept

    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """Export contacts, or one PyMOL object per top-ranked seed path.

        With ``residues=...``, rank nodes on the seed-focused geodesic union
        and draw the shortest seed-connecting path through each top degree
        residue and each top edge-betweenness edge. Covalent and contact hops
        of a path live in the **same** ``path_*`` group.
        """
        residues = kwargs.pop("residues", None)
        require = kwargs.pop("require", "any")
        top_n = kwargs.pop("top_n", 10)
        exclude_seeds = kwargs.pop("exclude_seeds", True)
        n_paths = kwargs.pop("n_paths", None)
        min_hops = kwargs.pop("min_hops", 1)
        maximal_only = kwargs.pop("maximal_only", False)
        endpoints = kwargs.pop("endpoints", None)
        disable_paths = kwargs.pop("disable_paths", True)
        if residues is not None:
            from kinship.visualization.pymol_export import export_graph_paths_to_pymol

            if format.lower() != "pymol":
                raise ValueError("Residue-focused visualization currently supports PyMOL")
            full = self.to_networkx()
            seed_ids = resolve_residue_nodes(full, residues)
            labels: Optional[List[str]] = None
            if endpoints is None:
                ranked = self.rank_nodes(residues=residues, require=require)
                focused = self.to_networkx(residues=residues, require=require)
                labeled = paths_for_top_ranked(
                    focused,
                    ranked,
                    sorted(seed_ids),
                    top_n=top_n,
                    exclude_seeds=exclude_seeds,
                    walk_graph=full,
                )
                if not labeled:
                    labeled = [
                        ("seed_pair", path)
                        for path in seed_pair_geodesics(full, residues)
                    ]
                labels = [item[0] for item in labeled]
                paths = [item[1] for item in labeled]
            else:
                if endpoints == "seeds":
                    raw = seed_pair_geodesics(full, residues)
                    if not raw:
                        raw = geodesics_through_residues(full, residues, require=require)
                    filter_endpoints = "any"
                else:
                    raw = geodesics_through_residues(full, residues, require=require)
                    filter_endpoints = endpoints
                paths = select_paths_for_pymol(
                    raw,
                    n_paths=n_paths,
                    min_hops=min_hops,
                    maximal_only=maximal_only,
                    seed_ids=seed_ids,
                    endpoints=filter_endpoints,
                )
            export_graph_paths_to_pymol(
                full,
                paths,
                output_path,
                disable_paths=disable_paths,
                path_labels=labels,
            )
            return
        super().visualize(output_path, format=format, **kwargs)

    def get_CPL(
        self,
        calculate_path: str = "all",
        exclude_single_points: bool = False,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> float:
        if residues is None:
            return super().get_CPL(
                calculate_path=calculate_path,
                exclude_single_points=exclude_single_points,
            )
        from kinship.core.interaction_network import InteractionNetwork

        class _Focused(InteractionNetwork):
            def __init__(self, graph):
                super().__init__(name="focused")
                self._graph = graph

            def to_networkx(self):
                return self._graph.copy()

        focused = _Focused(self.to_networkx(residues=residues, require=require))
        return focused.get_CPL(
            calculate_path=calculate_path,
            exclude_single_points=exclude_single_points,
        )

    def classify_nodes(
        self,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> Dict[str, str]:
        """Label nodes by incident edge kinds: isolated, covalent_only, contact_only, both."""
        graph = self.to_networkx(residues=residues, require=require)
        classes: Dict[str, str] = {}
        for node in graph.nodes:
            kinds: set[str] = set()
            for neighbor in graph.neighbors(node):
                kinds.update(graph[node][neighbor].get("edge_kind", set()))
            classes[node] = _classify_from_kinds(kinds)
        return classes

    def rank_nodes(
        self,
        metrics: Sequence[str] = ("degree", "betweenness"),
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> pd.DataFrame:
        """Rank residues by unweighted degree and/or betweenness centrality."""
        requested = tuple(metrics)
        allowed = {"degree", "betweenness"}
        unknown = set(requested) - allowed
        if unknown:
            raise ValueError(f"Unknown metrics {sorted(unknown)}; valid metrics are {sorted(allowed)}")

        graph = self.to_networkx(residues=residues, require=require)
        classes = self.classify_nodes(residues=residues, require=require)
        degree = dict(graph.degree())
        betweenness = (
            nx.betweenness_centrality(graph, weight=None)
            if graph.number_of_nodes()
            else {}
        )

        rows = []
        for node in graph.nodes:
            rows.append(
                {
                    "node_id": node,
                    "class": classes.get(node, "isolated"),
                    "degree": int(degree.get(node, 0)),
                    "betweenness": float(betweenness.get(node, 0.0)),
                }
            )
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        if "degree" in requested:
            frame["degree_rank"] = frame["degree"].rank(ascending=False, method="min").astype(int)
        if "betweenness" in requested:
            frame["betweenness_rank"] = frame["betweenness"].rank(ascending=False, method="min").astype(int)
        sort_cols = [col for col in ("betweenness", "degree") if col in requested]
        return frame.sort_values(sort_cols, ascending=False).reset_index(drop=True)
