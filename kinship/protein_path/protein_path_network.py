"""Protein path network: contacts plus covalent/peptide neighbors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import networkx as nx
import pandas as pd
from MDAnalysis import Universe

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.detectors.base import Interaction
from kinship.core.kinship_network import KINSHIPNetwork
from kinship.protein_path.constants import (
    DISULFIDE_SG_CUTOFF,
    PEPTIDE_CN_CUTOFF,
    VALID_SCORES,
)
from kinship.protein_path.contacts import (
    as_interactions,
    endpoint_graph_id,
    filter_protein_contacts,
    is_protein_protein,
)
from kinship.protein_path.graph import build_residue_graph
from kinship.protein_path.ranking import classify_graph_nodes, rank_graph_nodes
from kinship.protein_path.shortest_paths import (
    maximal_shortest_paths,
    paths_for_top_ranked,
    resolve_residue_nodes,
    seed_pair_shortest_paths,
    select_paths_for_pymol,
    shortest_path_subgraph_for_residues,
    shortest_paths_through_residues,
)
from kinship.protein_path.topology import (
    covalent_neighbors_from_universe,
    protein_nodes_from_universe,
)
from kinship.preparation.prep_topology import assign_chain_ids, needs_chain_assignment
from kinship.visualization.pymol_export import (
    export_graph_paths_to_pymol,
    write_dual_pymol,
)


def _residue_scores_by_metric(ranked) -> dict:
    """Separate sphere scores so betweenness and degree are not mixed."""
    scores = {"betweenness": {}, "degree": {}}
    if ranked.empty:
        return scores
    for row in ranked.itertuples():
        scores["betweenness"][row.node_id] = float(row.betweenness)
        scores["degree"][row.node_id] = float(row.degree)
    return scores


class ProteinPathNetwork(KINSHIPNetwork):
    """Residue graph containing protein contacts and covalent neighbors.

    Nodes are protein residues from a topology. Edges are occupancy- or
    conservation-filtered protein–protein contacts plus peptide (optionally
    disulfide) bonds, so shortest paths and betweenness can walk the chain.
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
        """Build from a topology and occupancy-filtered protein contacts."""
        network = cls(
            name=name or Path(str(topology)).stem,
            topology=topology,
            include_disulfides=include_disulfides,
            peptide_cutoff=peptide_cutoff,
        )
        items, occupancies = as_interactions(interactions)
        kept = filter_protein_contacts(
            items,
            min_score=min_occupancy,
            occupancies=occupancies,
            exclude_types=exclude_types,
        )
        if kept:
            source = (
                interactions.source_file
                if isinstance(interactions, ContactResult)
                else str(topology)
            )
            network.add_result(
                "contacts",
                ContactResult(
                    interactions=kept,
                    source_file=source or str(topology),
                    metadata={
                        "source_id": "contacts",
                        "min_occupancy": min_occupancy,
                    },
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
        """Build from conserved KIN contacts plus covalent neighbors."""
        if not hasattr(kin, "find_conserved_interactions"):
            raise TypeError(
                "from_kin requires a KINNetwork "
                "(or object with find_conserved_interactions)"
            )
        conserved = kin.find_conserved_interactions(min_conservation)
        network = cls.from_structure(
            topology,
            conserved,
            name=name or getattr(kin, "name", None) or Path(str(topology)).stem,
            include_disulfides=include_disulfides,
            peptide_cutoff=peptide_cutoff,
        )
        network.metadata["min_conservation"] = (
            kin.conserved_threshold
            if min_conservation is None
            else min_conservation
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
        if score == "conservation" and hasattr(
            network, "find_conserved_interactions"
        ):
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
    ) -> nx.Graph:
        """Return the full graph or its seed-focused shortest-path union.
        We overwrite the parent here to properly include the additional covalent edges.
        """
        graph = build_residue_graph(
            self._protein_nodes,
            self._covalent_edges,
            self.interactions,
        )
        if residues is not None:
            return shortest_path_subgraph_for_residues(
                graph, residues, require=require
            )
        return graph

    def list_shortest_paths(
        self,
        residues: Sequence[Any],
        require: str = "any",
        *,
        maximal_only: bool = False,
    ) -> List[List[str]]:
        """List all-pairs shortest paths containing the listed residues."""
        paths = shortest_paths_through_residues(
            self.to_networkx(), residues, require=require
        )
        return maximal_shortest_paths(paths) if maximal_only else paths

    def focused_interactions(
        self,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> List[Interaction]:
        """Protein contacts whose endpoints both lie on the focused paths."""
        if residues is None:
            return [
                item for item in self.interactions if is_protein_protein(item)
            ]
        nodes = set(self.to_networkx(residues=residues, require=require).nodes)
        kept = []
        for interaction in self.interactions:
            if not is_protein_protein(interaction):
                continue
            res1 = endpoint_graph_id(interaction.endpoint1, self._protein_nodes)
            res2 = endpoint_graph_id(interaction.endpoint2, self._protein_nodes)
            if res1 in nodes and res2 in nodes:
                kept.append(interaction)
        return kept

    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """Write path dashes plus residue spheres scaled by betweenness and by degree."""
        if format.lower() != "pymol":
            raise ValueError("Residue-focused visualization currently supports PyMOL")

        residues = kwargs.pop("residues", None)
        require = kwargs.get("require", "any")
        graph = (
            self.to_networkx()
            if residues is None
            else self.to_networkx(residues=residues, require=require)
        )
        residue_score_files = _residue_scores_by_metric(rank_graph_nodes(graph))

        if residues is None:
            write_dual_pymol(
                output_path,
                interactions=self.focused_interactions(),
                residue_score_files=residue_score_files,
            )
            return

        full = self.to_networkx()
        paths, labels = self._paths_for_pymol(full, residues, kwargs)
        disable_paths = kwargs.pop("disable_paths", True)
        write_dual_pymol(
            output_path,
            residue_score_files=residue_score_files,
            score_name="paths",
            write_interactions=lambda path: export_graph_paths_to_pymol(
                full,
                paths,
                path,
                disable_paths=disable_paths,
                path_labels=labels,
            ),
        )

    def _paths_for_pymol(self, full, residues, options):
        require = options.pop("require", "any")
        endpoints = options.pop("endpoints", None)
        seed_ids = resolve_residue_nodes(full, residues)
        if endpoints is None:
            focused = shortest_path_subgraph_for_residues(
                full, residues, require=require
            )
            labeled = paths_for_top_ranked(
                focused,
                rank_graph_nodes(focused),
                sorted(seed_ids),
                top_n=options.pop("top_n", 10),
                exclude_seeds=options.pop("exclude_seeds", True),
                walk_graph=full,
            ) or [
                ("seed_pair", path)
                for path in seed_pair_shortest_paths(full, residues)
            ]
            return [path for _, path in labeled], [label for label, _ in labeled]

        if endpoints == "seeds":
            raw = seed_pair_shortest_paths(full, residues)
            if not raw:
                raw = shortest_paths_through_residues(
                    full, residues, require=require
                )
            path_endpoints = "any"
        else:
            raw = shortest_paths_through_residues(full, residues, require=require)
            path_endpoints = endpoints
        return select_paths_for_pymol(
            raw,
            n_paths=options.pop("n_paths", None),
            min_hops=options.pop("min_hops", 1),
            maximal_only=options.pop("maximal_only", False),
            seed_ids=seed_ids,
            endpoints=path_endpoints,
        ), None

    def classify_nodes(
        self,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> Dict[str, str]:
        """Classify nodes by whether their edges are contacts or covalent."""
        graph = self.to_networkx(residues=residues, require=require)
        return classify_graph_nodes(graph)

    def rank_nodes(
        self,
        metrics: Sequence[str] = ("degree", "betweenness"),
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> pd.DataFrame:
        """Rank nodes by unweighted degree and/or betweenness."""
        graph = self.to_networkx(residues=residues, require=require)
        return rank_graph_nodes(graph, metrics=metrics)
