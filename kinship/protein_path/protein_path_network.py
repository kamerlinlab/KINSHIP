"""Protein path network: contacts plus covalent/peptide neighbors."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import networkx as nx
import pandas as pd

from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.core.contact_result import ContactResult
from kinship.core.interaction import Interaction
from kinship.core.interaction_network import InteractionNetwork
from kinship.protein_path.communication import (
    ROLE_COLORS,
    SINK_SPHERE_SCALE,
    _Engine,
    representative_paths,
    sink_communication_profile,
)
from kinship.protein_path.constants import (
    DISULFIDE_SG_CUTOFF,
    PEPTIDE_CN_CUTOFF,
    VALID_SCORES,
)
from kinship.core.endpoints import MoleculeKind
from kinship.protein_path.contacts import (
    as_interactions,
    endpoint_graph_id,
    filter_protein_contacts,
    is_path_contact,
    score_contacts,
)
from kinship.protein_path.correlation import residue_motion_correlation
from kinship.protein_path.graph import apply_motion_correlation, build_residue_graph
from kinship.protein_path.ranking import classify_graph_nodes, rank_graph_nodes
from kinship.protein_path.shortest_paths import (
    paths_for_top_ranked,
    resolve_residue_nodes,
    seed_pair_shortest_paths,
    select_paths_for_pymol,
    shortest_path_subgraph_for_residues,
    shortest_paths_through_residues,
)
from kinship.protein_path.topology import (
    covalent_neighbors_from_universe,
    ligand_nodes_from_universe,
    protein_nodes_from_universe,
)
from kinship.preparation.prep_topology import labelled_universe


COMMUNICATION_VIEW_OPTIONS = {
    "weighted", "tolerance", "profile", "n_null", "null", "seed", "top_n", "disable_paths",
}
PROFILE_OPTIONS = {"n_null", "null", "seed"}
TOP_RANKED_VIEW_OPTIONS = {"require", "endpoints", "top_n", "exclude_seeds", "disable_paths"}
ENDPOINT_VIEW_OPTIONS = {
    "require", "endpoints", "n_paths", "min_hops", "maximal_only", "disable_paths",
}


def _reject_unused(options, allowed, mode: str) -> None:
    unused = sorted(set(options) - set(allowed))
    if unused:
        raise TypeError(f"visualize({mode}) does not use: {', '.join(unused)}")


def _check_visualize_options(options) -> None:
    """Raise for options the chosen ``visualize`` mode would silently ignore."""
    if "sinks" in options:
        rest = {key: value for key, value in options.items() if key != "sinks"}
        _reject_unused(rest, COMMUNICATION_VIEW_OPTIONS, "sinks=...")
        if rest.get("profile") is not None and PROFILE_OPTIONS & set(rest):
            raise TypeError(
                "visualize(sinks=..., profile=...) does not use "
                f"{', '.join(sorted(PROFILE_OPTIONS & set(rest)))}: "
                "they were set when the profile was computed"
            )
    elif "residues" in options:
        rest = {key: value for key, value in options.items() if key != "residues"}
        if rest.get("endpoints") is None:
            _reject_unused(rest, TOP_RANKED_VIEW_OPTIONS, "residues=...")
        else:
            _reject_unused(rest, ENDPOINT_VIEW_OPTIONS, "residues=..., endpoints=...")
    else:
        _reject_unused(options, (), "")


def _warn_empty_focus(graph: nx.Graph, residues) -> None:
    missing = [
        spec for spec in residues
        if spec is not None and not resolve_residue_nodes(graph, [spec])
    ]
    if missing:
        reason = f"residues {missing} match no graph node"
    else:
        reason = "no single shortest path contains every seed (require='all')"
    warnings.warn(
        f"The focused graph is empty: {reason}. With three or more scattered "
        "seeds require='all' is usually empty; to score a site use "
        "communication_profile(sinks=...).",
        UserWarning,
        stacklevel=3,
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


class ProteinPathNetwork(InteractionNetwork):
    """Residue graph containing protein contacts and covalent neighbors.

    Nodes are protein residues from a topology. Edges are occupancy- or
    conservation-filtered protein–protein contacts plus peptide (optionally
    disulfide) bonds, so shortest paths and betweenness can walk the chain.

    With ``ligands=`` (named as for :meth:`ContactAnalyzer.analyze`), each
    named ligand is also a node, joined by its contacts with protein residues
    and other named ligands. Paths may pass through a ligand and a ligand may
    be a sink or seed, but only protein residues are ranked: ligand nodes get
    no row in :meth:`rank_nodes` or :meth:`communication_profile` and no
    sphere in :meth:`visualize`.

    Residues of interest are given in one of two ways:

    - ``sinks=`` (:meth:`communication_profile`, :meth:`communication_paths`,
      ``visualize(sinks=...)``) names a functional site. Scores use weighted
      edge lengths on the full graph, and each residue gets a hub/bottleneck
      ``role``. Roles exist only here.
    - ``residues=`` with ``require=`` (:meth:`to_networkx`, :meth:`rank_nodes`,
      :meth:`classify_nodes`, :meth:`focused_interactions`,
      ``visualize(residues=...)``) restricts the graph to unweighted shortest
      paths through seed residues. See :meth:`to_networkx`.

    Edge lengths are ``1 - ln(occupancy)`` (1 for peptide bonds) and are used
    only by the ``sinks=`` methods. Motion correlation is added to them only
    by :meth:`add_motion_correlation` or :meth:`set_motion_correlation`;
    passing a trajectory to :meth:`from_structure` does not add it.
    """

    def __init__(
        self,
        name: str = "ProteinPathNetwork",
        topology: Optional[Union[str, Path]] = None,
        *,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
        disulfide_cutoff: float = DISULFIDE_SG_CUTOFF,
        ligands=None,
    ):
        super().__init__(name)
        self.topology = str(topology) if topology is not None else None
        self.trajectory = None
        self.include_disulfides = include_disulfides
        self.peptide_cutoff = peptide_cutoff
        self.disulfide_cutoff = disulfide_cutoff
        self.ligands = ligands
        self._protein_nodes: Dict[str, Dict[str, Any]] = {}
        self._ligand_nodes: Dict[str, Dict[str, Any]] = {}
        self._covalent_edges: List[Tuple[str, str, str]] = []
        self._motion_correlation: Optional[pd.DataFrame] = None
        if self.topology:
            self._load_topology(self.topology)

    def _load_topology(self, topology: Union[str, Path]) -> None:
        universe = labelled_universe(topology)
        self._protein_nodes = protein_nodes_from_universe(universe)
        self._ligand_nodes = ligand_nodes_from_universe(universe, self.ligands) if self.ligands else {}
        self._covalent_edges = covalent_neighbors_from_universe(
            universe,
            peptide_cutoff=self.peptide_cutoff,
            include_disulfides=self.include_disulfides,
            disulfide_cutoff=self.disulfide_cutoff,
        )
        self.topology = str(topology)
        self.metadata["topology"] = self.topology
        self.metadata["n_covalent_edges"] = len(self._covalent_edges)
        self.metadata["ligand_nodes"] = sorted(self._ligand_nodes)

    @classmethod
    def from_structure(
        cls,
        topology: Union[str, Path],
        interactions: Union[ContactResult, Sequence[Interaction], None] = None,
        *,
        trajectory: Optional[Union[str, Path, List[str]]] = None,
        min_occupancy: float = 0.0,
        exclude_types: Optional[Iterable[Any]] = None,
        name: Optional[str] = None,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
        ligands=None,
        **analyze_kwargs,
    ) -> "ProteinPathNetwork":
        """Build from a topology and occupancy-filtered protein contacts.

        When ``interactions`` is ``None``, contacts are computed from the
        topology (and ``trajectory``, if given) with binary scoring, passing
        ``ligands`` and ``analyze_kwargs`` such as ``stride`` or ``n_jobs`` to
        :meth:`ContactAnalyzer.analyze`. Pass ``[]`` for peptide bonds only.
        When ``interactions`` is given, ``analyze_kwargs`` would have no effect
        and raise a ``TypeError``.

        ``trajectory`` is used to compute contacts (when none are passed) and is
        kept as the default for :meth:`add_motion_correlation`. It does not add
        motion correlation to the edge lengths by itself. For a single
        structure every contact has occupancy 1, so every edge has length 1.

        ``ligands`` makes each named ligand a node (see the class docstring).
        Contacts with any other ligand are left out with a warning.
        """
        if interactions is not None and analyze_kwargs:
            raise TypeError(
                f"from_structure() got {', '.join(sorted(analyze_kwargs))}, which go to "
                "ContactAnalyzer.analyze and are unused when contacts are passed"
            )
        if interactions is None:
            interactions = ContactAnalyzer(scoring="binary").analyze(
                str(topology), trajectory, ligands=ligands, **analyze_kwargs
            )
        network = cls(
            name=name or Path(str(topology)).stem,
            topology=topology,
            include_disulfides=include_disulfides,
            peptide_cutoff=peptide_cutoff,
            ligands=ligands,
        )
        network.trajectory = trajectory
        items, occupancies = as_interactions(interactions)
        kept = filter_protein_contacts(
            items,
            min_score=min_occupancy,
            occupancies=occupancies,
            exclude_types=exclude_types,
            ligand_nodes=network._ligand_nodes,
        )
        network._warn_left_out_ligands(items)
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
        **options,
    ) -> "ProteinPathNetwork":
        """Build from conserved KIN contacts plus covalent neighbors."""
        return cls.from_network(
            kin, topology, score="conservation", min_score=min_conservation, **options
        )

    @classmethod
    def from_network(
        cls,
        network: InteractionNetwork,
        topology: Union[str, Path],
        *,
        min_score: Optional[float] = None,
        score: str = "occupancy",
        name: Optional[str] = None,
        include_disulfides: bool = False,
        peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
        structure: Optional[str] = None,
        ligands=None,
    ) -> "ProteinPathNetwork":
        """Build from a KIN or KIF network using conservation or occupancy.

        ``ligands`` makes those ligands nodes, joined by the network's
        contacts with them (see the class docstring).

        ``score="conservation"`` keeps KIN contacts present in at least
        ``min_score`` of the structures (default: the KIN's
        ``conserved_threshold``). ``score="occupancy"`` keeps contacts whose
        occupancy is at least ``min_score`` (default 0).

        For an aligned KIN, conserved contacts are numbered for ``structure``,
        the structure ID that ``topology`` belongs to. It defaults to the
        structure analyzed from ``topology``.
        """
        if score not in VALID_SCORES:
            raise ValueError(f"score must be one of {sorted(VALID_SCORES)}")
        if score == "conservation":
            if not hasattr(network, "find_conserved_interactions"):
                raise TypeError(
                    "score='conservation' requires a KINNetwork "
                    "(or object with find_conserved_interactions)"
                )
            if min_score is None:
                min_score = network.conserved_threshold
            if getattr(network, "is_aligned", False):
                kept = network.find_conserved_interactions(min_score, structure=structure or topology)
            else:
                kept = network.find_conserved_interactions(min_score)
        else:
            min_score = min_score or 0.0
            occupancies = network.get_occupancies() if hasattr(network, "get_occupancies") else None
            kept = score_contacts(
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
            ligands=ligands,
        )
        path_network.metadata.update(score=score, min_score=min_score)
        return path_network

    def _warn_left_out_ligands(self, interactions) -> None:
        names = sorted({
            endpoint.node_id()
            for interaction in interactions
            if not is_path_contact(interaction, self._ligand_nodes)
            for endpoint in (interaction.endpoint1, interaction.endpoint2)
            if endpoint.kind == MoleculeKind.LIGAND
            and endpoint_graph_id(endpoint, self._ligand_nodes) not in self._ligand_nodes
        })
        if names:
            shown = ", ".join(names[:10]) + (f", and {len(names) - 10} more" if len(names) > 10 else "")
            warnings.warn(
                f"Contacts with ligands that are not graph nodes were left out: {shown}. "
                "Pass ligands=[...] to add them as nodes.",
                UserWarning,
                stacklevel=3,
            )

    def add_motion_correlation(
        self,
        trajectory: Optional[Union[str, Path, List[str]]] = None,
        *,
        topology: Optional[Union[str, Path]] = None,
        selection: str = "name CA",
        stride: int = 1,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        method: str = "pearson",
    ) -> pd.DataFrame:
        """Compute residue motion correlation and use it in edge lengths.

        Every edge then has length ``1 - ln(occupancy * |C_ij|)``: short when a
        contact is persistent and the two residues move together. ``method``
        is ``"pearson"`` (DCCM) or ``"mi"`` (Gaussian generalized correlation,
        which also counts coupling along perpendicular directions). A ligand
        node moves with the center of its heavy atoms. Returns the
        correlation matrix so it can be saved and reused with
        :meth:`set_motion_correlation`. The trajectory defaults to the one
        passed to :meth:`from_structure`; a network from :meth:`from_kin` or
        :meth:`from_network` needs ``trajectory=``.

        Only :meth:`communication_profile`, :meth:`communication_paths`, and
        ``visualize(sinks=...)`` read edge lengths. :meth:`rank_nodes` and the
        ``residues=`` focused graph count steps, so this has no effect on them.
        """
        topology = topology or self.topology
        trajectory = trajectory or self.trajectory
        if topology is None or trajectory is None:
            raise ValueError("A topology and trajectory are needed to compute motion correlation")
        matrix = residue_motion_correlation(
            topology,
            trajectory,
            selection=selection,
            stride=stride,
            start=start,
            stop=stop,
            method=method,
            ligands=self.ligands if self._ligand_nodes else None,
        )
        self.set_motion_correlation(matrix)
        return matrix

    def set_motion_correlation(self, matrix: Optional[pd.DataFrame]) -> None:
        """Use a precomputed residue correlation matrix, or ``None`` to clear it."""
        if matrix is not None:
            if list(matrix.index) != list(matrix.columns):
                raise ValueError("Correlation matrix must have matching index and columns")
            if not set(matrix.index) & set(self.get_residues()):
                raise ValueError("Correlation matrix shares no residues with the network")
        self._motion_correlation = matrix
        self.metadata["motion_correlation"] = matrix is not None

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

        With ``residues`` (seeds: residue numbers, node ids, ``(chain, number)``
        pairs, or ligand names), the result is the union of every unweighted
        shortest path, between any two nodes, that contains:

        - ``require="any"``: at least one seed. A seed counts as a path end,
          so every node a seed can reach stays in; only edges off those
          shortest paths are dropped.
        - ``require="all"``: every seed, on the same path. With two seeds this
          is the corridor of shortest paths through both. With three or more
          scattered seeds it is usually empty, and a warning says so.

        One seed gives the same graph for both. To score residues against a
        site of several residues, use :meth:`communication_profile` with the
        site as ``sinks`` instead.
        """
        graph = build_residue_graph(
            self._protein_nodes,
            self._covalent_edges,
            self.interactions,
            ligand_nodes=self._ligand_nodes,
        )
        if self._motion_correlation is not None:
            apply_motion_correlation(graph, self._motion_correlation)
        if residues is not None:
            focused = shortest_path_subgraph_for_residues(
                graph, residues, require=require
            )
            if focused.number_of_nodes() == 0:
                _warn_empty_focus(graph, residues)
            return focused
        return graph

    def focused_interactions(
        self,
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> List[Interaction]:
        """Graph contacts whose endpoints both lie on the focused paths.

        ``residues`` and ``require`` select the focused graph as in
        :meth:`to_networkx`; without ``residues`` every graph contact is returned.
        """
        if residues is None:
            return [
                item for item in self.interactions if is_path_contact(item, self._ligand_nodes)
            ]
        nodes = set(self.to_networkx(residues=residues, require=require).nodes)
        known = {**self._protein_nodes, **self._ligand_nodes}
        kept = []
        for interaction in self.interactions:
            if not is_path_contact(interaction, self._ligand_nodes):
                continue
            res1 = endpoint_graph_id(interaction.endpoint1, known)
            res2 = endpoint_graph_id(interaction.endpoint2, known)
            if res1 in nodes and res2 in nodes:
                kept.append(interaction)
        return kept

    def communication_profile(
        self,
        sinks: Sequence[Any],
        *,
        weighted: bool = True,
        tolerance: float = 0.0,
        n_null: int = 100,
        null: str = "random",
        seed: Optional[int] = None,
        alpha: float = 0.05,
        hub_quantile: float = 0.8,
    ) -> pd.DataFrame:
        """Distance-weighted source→sink betweenness for every residue.

        ``sinks`` are the functional residues (e.g. an active site), and may
        include ligand nodes (by node id or residue name, e.g. ``"GTP"``).
        Every other protein residue is a source weighted by its distance to
        the sinks, so distal-to-site routes dominate. Scores are computed on
        the full graph; ligand nodes carry paths but get no row.
        ``tolerance`` > 0 also credits near-optimal paths (per step, in edge
        length units, below 1).
        See :mod:`kinship.protein_path.communication` for the definition.

        This is the only method that assigns hub/bottleneck roles. One row per
        protein residue, with columns ``node_id``, ``class`` (edge kinds, as in
        :meth:`classify_nodes`), ``degree``, ``contact_degree``,
        ``dist_to_sink``, ``source_weight``, ``betweenness_st``, ``z``, ``p``,
        and ``role``:

        - ``hub``: ``contact_degree`` (peptide bonds excluded) in the top
          ``1 - hub_quantile`` fraction.
        - ``bottleneck``: ``p < alpha`` against ``n_null`` random sink sets;
          with ``n_null=0``, ``betweenness_st`` in the top ``1 - hub_quantile``
          fraction of non-sink residues instead.
        - ``hub_bottleneck``: both; ``sink``: a sink; ``other``: neither.

        Edge lengths come from occupancy, plus motion correlation after
        :meth:`add_motion_correlation`; ``weighted=False`` counts steps.
        """
        return sink_communication_profile(
            self.to_networkx(),
            sinks,
            weighted=weighted,
            tolerance=tolerance,
            n_null=n_null,
            null=null,
            seed=seed,
            alpha=alpha,
            hub_quantile=hub_quantile,
        )

    def communication_paths(
        self,
        sinks: Sequence[Any],
        *,
        top_n: int = 10,
        weighted: bool = True,
        tolerance: float = 0.0,
    ) -> List[List[str]]:
        """Shortest paths from the most distal residues to their nearest sink."""
        graph = self.to_networkx()
        engine = _Engine(graph, weighted, tolerance)
        profile = sink_communication_profile(
            graph, sinks, weighted=weighted, n_null=0, _engine=engine
        )
        labeled = representative_paths(
            graph, profile, sinks, top_n=top_n, weighted=weighted, _engine=engine
        )
        return [path for _, path in labeled]

    def _visualize_communication(self, output_path: str, sinks, options) -> List[Path]:
        from kinship.visualization.pymol_export import export_graph_paths_to_pymol, write_dual_pymol

        weighted = options.pop("weighted", True)
        graph = self.to_networkx()
        engine = _Engine(graph, weighted, options.pop("tolerance", 0.0))
        profile = options.pop("profile", None)
        if profile is None:
            profile = sink_communication_profile(
                graph,
                sinks,
                n_null=options.pop("n_null", 0),
                null=options.pop("null", "random"),
                seed=options.pop("seed", None),
                _engine=engine,
            )
        labeled = representative_paths(
            graph,
            profile,
            sinks,
            top_n=options.pop("top_n", 10),
            _engine=engine,
        )
        scores = {
            "betweenness_st": dict(zip(profile["node_id"], profile["betweenness_st"])),
            "contact_degree": {
                node: float(value)
                for node, value in zip(profile["node_id"], profile["contact_degree"])
            },
        }
        disable_paths = options.pop("disable_paths", True)
        return write_dual_pymol(
            output_path,
            residue_score_files=scores,
            residue_categories=dict(zip(profile["node_id"], profile["role"])),
            category_colors=ROLE_COLORS,
            category_scales={"sink": SINK_SPHERE_SCALE},
            score_name="communication",
            write_interactions=lambda path: export_graph_paths_to_pymol(
                graph,
                [path for _, path in labeled],
                path,
                disable_paths=disable_paths,
                path_labels=[label for label, _ in labeled],
            ),
        )

    def visualize(self, output_path: str, **kwargs) -> List[Path]:
        """Write path dashes plus residue spheres scaled by betweenness and by degree.

        With ``sinks=[...]`` the spheres show distance-weighted source→sink
        betweenness and contact degree, and the dashes show paths from the
        most distal residues to the sinks (see :meth:`communication_profile`).
        Spheres are colored by role: hub_bottleneck coral, bottleneck purple,
        hub teal, sink black, other gray (``ROLE_COLORS``). Sinks always get a fixed, visible
        sphere size and are left out of the size scale. Pass ``profile=`` (a result of
        :meth:`communication_profile`) so roles use its p-values; otherwise
        ``n_null`` defaults to 0 and bottlenecks are the top 20% of scores.
        Options: ``profile``, ``n_null``, ``null``, ``seed`` (the last three
        only without ``profile``), ``weighted``, ``tolerance``, ``top_n``,
        ``disable_paths``.

        With ``residues=[...]`` (and ``require``, see :meth:`to_networkx`) the
        spheres are ranks on the focused graph and the dashes are
        seed-connecting paths through its top-ranked residues and edges
        (``top_n``, ``exclude_seeds``). With ``endpoints="seeds"`` or ``"any"``
        the dashes are raw shortest paths instead, limited by ``n_paths``,
        ``min_hops``, and ``maximal_only``.

        With neither, the dashes are every graph contact and there are no
        options. An option the chosen mode does not use raises ``TypeError``,
        including ``residues`` together with ``sinks``.
        """
        from kinship.visualization.pymol_export import export_graph_paths_to_pymol, write_dual_pymol

        _check_visualize_options(kwargs)
        sinks = kwargs.pop("sinks", None)
        if sinks is not None:
            return self._visualize_communication(output_path, sinks, kwargs)

        residues = kwargs.pop("residues", None)
        graph = (
            self.to_networkx()
            if residues is None
            else self.to_networkx(residues=residues, require=kwargs.get("require", "any"))
        )
        residue_score_files = _residue_scores_by_metric(rank_graph_nodes(graph))

        if residues is None:
            return write_dual_pymol(
                output_path,
                interactions=self.focused_interactions(),
                residue_score_files=residue_score_files,
            )

        full = self.to_networkx()
        paths, labels = self._paths_for_pymol(full, residues, kwargs)
        disable_paths = kwargs.pop("disable_paths", True)
        return write_dual_pymol(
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
        """Classify nodes by edge kind: isolated, covalent_only, contact_only, or both.

        These are not hub/bottleneck roles, which only
        :meth:`communication_profile` assigns. ``residues`` and ``require``
        select the focused graph as in :meth:`to_networkx`.
        """
        graph = self.to_networkx(residues=residues, require=require)
        return classify_graph_nodes(graph)

    def rank_nodes(
        self,
        metrics: Sequence[str] = ("degree", "betweenness"),
        residues: Optional[Sequence[Any]] = None,
        require: str = "any",
    ) -> pd.DataFrame:
        """Rank protein residues by unweighted degree and/or betweenness.

        With ``residues`` the ranking is over the seed-focused subgraph (see
        :meth:`to_networkx` for ``require``). Edge lengths, and so occupancy and
        motion correlation, are not used. For site-directed scores on the full
        graph, and for hub/bottleneck roles, use :meth:`communication_profile`.
        Ligand nodes count toward betweenness as intermediates but are not ranked.
        """
        graph = self.to_networkx(residues=residues, require=require)
        return rank_graph_nodes(graph, metrics=metrics)
