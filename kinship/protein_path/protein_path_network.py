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
    PATH_MODES,
    _Engine,
    distal_paths,
    sink_communication_profile,
    traffic_paths,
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
from kinship.protein_path.representative import representative_pair_paths
from kinship.protein_path.residues import resolve_residue_nodes
from kinship.protein_path.topology import (
    covalent_neighbors_from_universe,
    ligand_nodes_from_universe,
    protein_nodes_from_universe,
)
from kinship.preparation.prep_topology import labelled_universe


COMMUNICATION_VIEW_OPTIONS = {
    "weighted", "tolerance", "profile", "n_null", "null", "seed", "top_n", "disable_paths",
    "path_mode",
}
PAIR_VIEW_OPTIONS = {"within", "n_paths", "weighted", "disable_paths"}
PROFILE_OPTIONS = {"n_null", "null", "seed"}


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
    elif "pairs" in options:
        rest = {key: value for key, value in options.items() if key != "pairs"}
        _reject_unused(rest, PAIR_VIEW_OPTIONS, "pairs=...")
    else:
        _reject_unused(options, (), "")


def _single_node(graph: nx.Graph, spec) -> str:
    """The one graph node named by ``spec``; raise when it names none or several."""
    nodes = sorted(resolve_residue_nodes(graph, [spec]))
    if len(nodes) != 1:
        found = ", ".join(nodes) if nodes else "no residue"
        raise ValueError(
            f"{spec!r} matches {found}; name one residue, e.g. a node id or (chain, number)"
        )
    return nodes[0]


def _pair_list(pairs) -> List[Tuple[Any, Any]]:
    pairs = [] if isinstance(pairs, (str, bytes)) else list(pairs)
    if not pairs or not all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in pairs):
        raise ValueError("pairs must be a list of (source, target) pairs, e.g. [(\"DHA\", 348)]")
    return [tuple(pair) for pair in pairs]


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
    be a sink or a pair endpoint, but only protein residues are ranked: ligand nodes get
    no row in :meth:`rank_nodes` or :meth:`communication_profile` and no
    sphere in :meth:`visualize`.

    Residues of interest are given in one of two ways:

    - ``sinks=`` (:meth:`communication_profile`, :meth:`communication_paths`,
      ``visualize(sinks=...)``) names a functional site. Scores use weighted
      edge lengths on the full graph, and each residue gets a hub/bottleneck
      ``role``. Roles exist only here.
    - ``pairs=`` / two residues (:meth:`get_shortest_paths`,
      ``visualize(pairs=...)``) asks how specific residues connect: the
      shortest path and representative alternatives up to a length margin.

    Edge lengths are ``1 - ln(occupancy)`` (1 for peptide bonds) and are used
    only by the ``sinks=`` and ``pairs=`` methods. Motion correlation is added to them only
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

        Only the ``sinks=`` methods (:meth:`communication_profile`,
        :meth:`communication_paths`, ``visualize(sinks=...)``) and the pair
        methods (:meth:`get_shortest_paths`, ``visualize(pairs=...)``) read
        edge lengths. :meth:`rank_nodes` counts steps, so this has no effect
        on it.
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

    def to_networkx(self) -> nx.Graph:
        """Return the residue graph: contact edges plus covalent (peptide) edges.

        Overrides the parent to add the covalent edges and ligand nodes. Each
        edge has ``edge_kind``, ``occupancy``, and ``length`` (with motion
        correlation applied when set).
        """
        graph = build_residue_graph(
            self._protein_nodes,
            self._covalent_edges,
            self.interactions,
            ligand_nodes=self._ligand_nodes,
        )
        if self._motion_correlation is not None:
            apply_motion_correlation(graph, self._motion_correlation)
        return graph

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
        List only the destination, not residues suspected to be on the
        pathway: sinks are never sources. Every other protein residue is a
        source weighted by its distance to the nearest sink, so distal-to-site
        routes dominate. Each source sends paths to every reachable sink and
        each sink counts once, so with sinks in separate sites the site with
        more listed sinks dominates; run one profile per site instead. Scores are computed on
        the full graph; ligand nodes carry paths but get no row.
        ``tolerance`` > 0 also credits near-optimal paths (per step, in edge
        length units, below 1).
        See :mod:`kinship.protein_path.communication` for the definition.

        This is the only method that assigns hub/bottleneck roles. One row per
        protein residue, with columns ``node_id``, ``class`` (edge kinds, as in
        :meth:`classify_nodes`), ``degree``, ``contact_degree``,
        ``dist_to_sink``, ``source_weight``, ``betweenness_st``,
        ``null_median``, ``excess``, ``p``, and ``role``. ``null_median`` is
        the residue's median score over ``n_null`` random sink sets of the
        same size (traffic it would carry to a site elsewhere), ``excess`` is
        ``betweenness_st - null_median`` (traffic it carries because the sinks
        are these), and ``p`` is the fraction of sets, counting the observed
        one, scoring at least ``betweenness_st``; all three are NaN with
        ``n_null=0``. Roles:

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

    def get_shortest_paths(
        self,
        source: Any,
        target: Any,
        *,
        within: float = 0.1,
        n_paths: int = 5,
        weighted: bool = True,
    ) -> pd.DataFrame:
        """Representative near-shortest paths between two residues.

        ``source`` and ``target`` each name one node: a residue number, node
        id, ``(chain, number)`` pair, or ligand name. Paths are measured in
        edge lengths (occupancy, plus motion correlation if added);
        ``weighted=False`` counts steps.

        The first row is the shortest path. Up to ``n_paths - 1`` more are
        chosen from every path up to ``within`` longer than the shortest
        (``within=0.1``: 10% longer), each adding the most edges not yet
        covered, so together they show the distinct routes rather than small
        variations of one. ``within=0`` keeps only shortest paths.

        Columns: ``path`` (node ids), ``hops``, ``length``, ``length_excess`` (fraction
        longer than the shortest), and ``coverage`` (cumulative share of edge
        usage across the candidate paths covered by the paths so far).
        Raises ``networkx.NetworkXNoPath`` when the residues are not connected.
        See :mod:`kinship.protein_path.representative` for the method.
        """
        graph = self.to_networkx()
        frame, _ = representative_pair_paths(
            graph,
            _single_node(graph, source),
            _single_node(graph, target),
            within=within,
            n_paths=n_paths,
            weighted=weighted,
        )
        return frame

    def communication_paths(
        self,
        sinks: Sequence[Any],
        *,
        path_mode: str = "traffic",
        top_n: int = 10,
        weighted: bool = True,
        tolerance: float = 0.0,
    ) -> List[List[str]]:
        """Source→sink shortest paths that summarize communication into the sinks.

        ``path_mode`` picks which paths:

        - ``"traffic"``: the paths carrying the most source→sink traffic (the
          paths behind ``betweenness_st``), chosen to cover as much of it as
          possible. A sink that carries little traffic may get no path.
        - ``"every_sink"``: as ``"traffic"``, but every reachable sink first
          gets its best path, so there are at least as many paths as sinks.
        - ``"distal"``: one path from each of the ``top_n`` residues farthest
          from the sinks to its nearest sink.
        """
        graph = self.to_networkx()
        engine = _Engine(graph, weighted, tolerance)
        labeled = self._communication_paths(graph, engine, sinks, path_mode, top_n)
        return [path for _, path in labeled]

    @staticmethod
    def _communication_paths(graph, engine, sinks, path_mode, top_n, profile=None):
        if path_mode not in PATH_MODES:
            raise ValueError(f"path_mode must be one of {', '.join(PATH_MODES)}")
        if path_mode == "distal":
            if profile is None:
                profile = sink_communication_profile(graph, sinks, n_null=0, _engine=engine)
            return distal_paths(graph, profile, sinks, top_n=top_n, _engine=engine)
        return traffic_paths(
            graph, sinks, top_n=top_n, every_sink=path_mode == "every_sink", _engine=engine
        )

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
        path_mode = options.pop("path_mode", "traffic")
        labeled = self._communication_paths(
            graph, engine, sinks, path_mode, options.pop("top_n", 10), profile=profile
        )
        drawn = {node for _, path in labeled for node in path}
        missing = sorted(resolve_residue_nodes(graph, sinks) - drawn)
        notes = [f"Paths: path_mode={path_mode!r}."]
        if missing:
            notes.append(f"Sinks on no drawn path: {', '.join(missing)}.")
        scores = {
            "betweenness_st": dict(zip(profile["node_id"], profile["betweenness_st"])),
            "contact_degree": {
                node: float(value)
                for node, value in zip(profile["node_id"], profile["contact_degree"])
            },
        }
        if profile["excess"].notna().any():
            # Spheres cannot be negative: residues below their baseline get none.
            scores["excess"] = {
                node: max(float(value), 0.0)
                for node, value in zip(profile["node_id"], profile["excess"])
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
                notes=notes,
            ),
        )

    def _visualize_pairs(self, output_path: str, pairs, options) -> List[Path]:
        from kinship.visualization.pymol_export import export_graph_paths_to_pymol, write_dual_pymol

        graph = self.to_networkx()
        settings = {
            "within": options.pop("within", 0.1),
            "n_paths": options.pop("n_paths", 5),
            "weighted": options.pop("weighted", True),
        }
        disable_paths = options.pop("disable_paths", True)
        paths, labels, names, corridors = [], [], [], []
        for number, (first, second) in enumerate(_pair_list(pairs), start=1):
            source, target = _single_node(graph, first), _single_node(graph, second)
            try:
                frame, usage = representative_pair_paths(graph, source, target, **settings)
            except nx.NetworkXNoPath:
                warnings.warn(f"No path between {source} and {target}; pair skipped", UserWarning, stacklevel=3)
                continue
            prefix = f"pair_{number:02d}"
            for rank, row in enumerate(frame.itertuples(), start=1):
                paths.append(row.path)
                names.append(f"{prefix}_path_{rank}")
                labels.append(
                    f"{source} -> {target}: length {row.length:.2f} (+{row.length_excess:.0%}), "
                    f"covers {row.coverage:.0%}"
                )
            corridors.append((f"{prefix}_corridor", usage))
        notes = [
            f"Paths up to {settings['within']:.0%} longer than the shortest, "
            f"up to {settings['n_paths']} per pair, the first is the shortest."
        ]
        return write_dual_pymol(
            output_path,
            residue_score_files={},
            score_name="pairs",
            write_interactions=lambda path: export_graph_paths_to_pymol(
                graph,
                paths,
                path,
                disable_paths=disable_paths,
                path_labels=labels,
                score_name="pairs",
                path_names=names,
                corridors=corridors,
                collection="All_Pair_Paths",
                notes=notes,
            ),
        )

    def visualize(self, output_path: str, **kwargs) -> List[Path]:
        """Write path dashes plus residue spheres scaled by betweenness and by degree.

        With ``pairs=[(source, target), ...]`` the dashes are, for each pair,
        the representative paths of :meth:`get_shortest_paths` (groups
        ``pair_01_path_1`` onward; the first is the shortest) and a gray
        ``pair_01_corridor`` of every edge on a candidate path, thicker where
        more candidates use it, all directly under ``All_Pair_Paths``
        (show one pair with ``enable pair_01_*``). Options: ``within``, ``n_paths``,
        ``weighted``, ``disable_paths``. No sphere file is written.

        With ``sinks=[...]`` the spheres show distance-weighted source→sink
        betweenness and contact degree, plus its ``excess`` over random sink
        sets (negative excess drawn as 0) when the profile has a null model
        (``profile=`` or ``n_null`` > 0), and the dashes show source→sink paths
        chosen by ``path_mode`` (``"traffic"``, ``"every_sink"``, or
        ``"distal"``; see :meth:`communication_paths`). The script names any
        sink that no drawn path reaches.
        Spheres are colored by role: hub_bottleneck coral, bottleneck purple,
        hub teal, sink black, other gray (``ROLE_COLORS``). Sinks always get a fixed, visible
        sphere size and are left out of the size scale. Pass ``profile=`` (a result of
        :meth:`communication_profile`) so roles use its p-values; otherwise
        ``n_null`` defaults to 0 and bottlenecks are the top 20% of scores.
        Options: ``profile``, ``n_null``, ``null``, ``seed`` (the last three
        only without ``profile``), ``path_mode``, ``weighted``, ``tolerance``,
        ``top_n``, ``disable_paths``.

        With neither, the dashes are every graph contact, the spheres are
        betweenness and degree (:meth:`rank_nodes`), and there are no options.
        An option the chosen mode does not use raises ``TypeError``, including
        ``pairs`` together with ``sinks``.
        """
        from kinship.visualization.pymol_export import write_dual_pymol

        _check_visualize_options(kwargs)
        sinks = kwargs.pop("sinks", None)
        if sinks is not None:
            return self._visualize_communication(output_path, sinks, kwargs)
        pairs = kwargs.pop("pairs", None)
        if pairs is not None:
            return self._visualize_pairs(output_path, pairs, kwargs)

        graph = self.to_networkx()
        return write_dual_pymol(
            output_path,
            interactions=[
                item for item in self.interactions if is_path_contact(item, self._ligand_nodes)
            ],
            residue_score_files=_residue_scores_by_metric(rank_graph_nodes(graph)),
        )

    def classify_nodes(self) -> Dict[str, str]:
        """Classify nodes by edge kind: isolated, covalent_only, contact_only, or both.

        These are not hub/bottleneck roles, which only
        :meth:`communication_profile` assigns.
        """
        return classify_graph_nodes(self.to_networkx())

    def rank_nodes(self, metrics: Sequence[str] = ("degree", "betweenness")) -> pd.DataFrame:
        """Rank protein residues by unweighted degree and/or betweenness.

        Edge lengths, and so occupancy and motion correlation, are not used.
        For site-directed scores, and for hub/bottleneck roles, use
        :meth:`communication_profile`. Ligand nodes count toward betweenness
        as intermediates but are not ranked.
        """
        graph = self.to_networkx()
        return rank_graph_nodes(graph, metrics=metrics)
