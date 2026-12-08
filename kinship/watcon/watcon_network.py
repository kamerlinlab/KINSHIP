"""WatCon orchestration built on KINSHIP contact and network primitives."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from kinship.analysis.classification import ClassificationAnalyzer, split_by_labels
from kinship.analysis.importance_table import build_importance_table, member_tokens
from kinship.analysis.regression import RegressionAnalyzer
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.core.contact_result import ContactResult
from kinship.watcon.ligand_atoms import assign_ligand_trajectory_atoms
from kinship.core.interaction import Interaction
from kinship.core.interaction_network import InteractionNetwork
from kinship.watcon.analysis import (
    build_water_graph,
    interaction_counts,
    network_summary,
    per_residue_hydration,
)
from kinship.watcon.conservation import spatial_conservation
from kinship.watcon.geometry import (
    classify_water_geometry as calculate_water_geometry,
    cluster_angle_pairs,
)
from kinship.watcon.models import WaterAnalysisSummary, WaterCommonalityResult
from kinship.water.models import WaterSite
from kinship.contacts.options import AnalysisOptions
from kinship.contacts.selections import LigandSpec
from kinship.water.coordinates import extract_water_coordinates

logger = logging.getLogger(__name__)


class WatConNetwork(InteractionNetwork):
    """Analyze individual-water and spatial water-site interaction networks."""

    def __init__(
        self,
        name: str = "WatConNetwork",
        contact_analyzer_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name)
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.conserved_threshold = 0.5
        self.water_coordinates: Dict[str, np.ndarray] = {}
        self.structure_topologies: Dict[str, str] = {}
        self.shared_sites: Dict[int, WaterSite] = {}
        self.trajectory_target_values: Optional[np.ndarray] = None
        self.trajectory_target_type: Optional[str] = None
        self.regression_analyzer: Optional[RegressionAnalyzer] = None
        self.classification_analyzer: Optional[ClassificationAnalyzer] = None
        self.water_importance_scores: Dict[str, float] = {}
        self.water_conservation_scores: Dict[str, float] = {}
        self.water_conserved_interactions: tuple[tuple, ...] = ()
        self.analysis_result: Optional[WaterAnalysisSummary] = None
        self.commonality_result: Optional[WaterCommonalityResult] = None
        self.geometry_result: Optional[pd.DataFrame] = None

    def _clear_derived(self) -> None:
        self.water_importance_scores = {}
        self.analysis_result = None
        self.commonality_result = None
        self.regression_analyzer = None
        self.classification_analyzer = None

    @property
    def contact_results(self) -> Dict[str, ContactResult]:
        """Compatibility alias for canonical per-source results."""
        return self.results

    @property
    def structures(self) -> Dict[str, List[Interaction]]:
        """Derived per-structure interaction view."""
        return {
            source_id: list(result.interactions)
            for source_id, result in self.results.items()
        }

    def _add_source(self, source_id: str, result: ContactResult) -> None:
        self.add_structure(
            source_id,
            contact_result=result,
            water_mode=result.metadata.get("water_mode") or "individual",
        )

    @property
    def trajectory_result(self) -> Optional[ContactResult]:
        return self.results.get("trajectory")

    def add_structure(
        self,
        structure_id: str,
        interactions: Optional[List[Interaction]] = None,
        topology: Optional[str] = None,
        trajectory: Optional[str] = None,
        water_mode: str = "individual",
        contact_result: Optional[ContactResult] = None,
        tag_selection: Optional[str] = None,
        water_contacts_only: bool = False,
        **analyze_kwargs,
    ) -> None:
        """Add contacts and store water oxygens. Does not cluster sites.

        With ``topology``, contacts are computed with waters included. By
        default every contact is kept: protein, nucleic-acid, and ligand
        contacts with each other and with waters. ``water_contacts_only=True``
        keeps only contacts that involve a water or water site. An
        ``active_region`` limits the waters only, never the other contacts.
        """
        if water_mode not in {"individual", "clustered"}:
            raise ValueError("water_mode must be 'individual' or 'clustered'")

        options = {
            "fast": True,
            "include_waters": True,
            "water_mode": water_mode,
            "water_contacts_only": water_contacts_only,
            **analyze_kwargs,
        }
        if contact_result is None and topology is not None:
            contact_result = self.contact_analyzer.analyze(topology, trajectory, **options)
        if contact_result is None:
            contact_result = ContactResult(
                interactions=list(interactions or []),
                source_file=topology or structure_id,
                metadata={"water_mode": water_mode},
            )
        if interactions is not None and contact_result.interactions != interactions:
            contact_result = ContactResult(
                interactions=list(interactions),
                source_file=contact_result.source_file,
                metadata={**contact_result.metadata, "water_mode": water_mode},
            )
        contacts = list(contact_result.interactions)

        if topology is not None:
            from MDAnalysis import Universe

            universe = Universe(topology, trajectory) if trajectory else Universe(topology)
            analysis = AnalysisOptions(**options)
            water_names = analysis.water_names
            # Water heavy atoms in the region or shell: the same waters the analysis
            # scored. As there, an active region applies to trajectories only.
            water_limit = analysis.water_heavy_selection(
                universe,
                LigandSpec.parse(analysis.ligands).clause,
                use_region=len(universe.trajectory) > 1,
            )
            contacts = assign_ligand_trajectory_atoms(
                contacts,
                universe,
                water_selection=water_limit,
                stride=int((contact_result.metadata or {}).get("stride") or 1),
            )
            contact_result = ContactResult(
                interactions=contacts,
                scores=contact_result.scores,
                scoring_type=contact_result.scoring_type,
                source_file=contact_result.source_file,
                metadata=contact_result.metadata,
                score_channels=contact_result.score_channels,
            )
            coordinates, _, _ = extract_water_coordinates(
                universe, selection=water_limit, water_names=water_names
            )
            self.water_coordinates[structure_id] = coordinates
            self.structure_topologies[structure_id] = topology
            if tag_selection:
                self._tag_active_region(contacts, universe, tag_selection)

        self.add_result(
            structure_id,
            contact_result,
            replace=structure_id in self.results,
        )

    @staticmethod
    def _tag_active_region(
        interactions: Sequence[Interaction],
        universe,
        selection: str,
    ) -> None:
        selected = {
            (int(residue.resid), str(residue.segid or ""))
            for residue in universe.select_atoms(selection).residues
        }
        selected_resids = {resid for resid, _ in selected}
        for interaction in interactions:
            macro_resid = None
            if interaction.endpoint1.is_water and not interaction.endpoint2.is_water:
                macro_resid = interaction.endpoint2.number
            elif interaction.endpoint2.is_water and not interaction.endpoint1.is_water:
                macro_resid = interaction.endpoint1.number
            interaction.metadata["active_region"] = macro_resid in selected_resids

    def add_trajectory(
        self,
        topology: str,
        trajectory: str,
        target_values: np.ndarray,
        target_type: str = "continuous",
        water_mode: str = "individual",
        **analyze_kwargs,
    ) -> None:
        """Analyze a trajectory and prepare KIF-style water importance scoring.

        ``target_values`` has one value per analyzed frame: a collective
        variable (``target_type="continuous"``), or a state label with two
        values (``"categorical"``). Takes the same options as
        :meth:`add_structure`, including ``water_contacts_only``.
        """
        if target_type not in {"continuous", "categorical"}:
            raise ValueError("target_type must be 'continuous' or 'categorical'")
        options = {
            "fast": True,
            "include_waters": True,
            "water_mode": water_mode,
            **analyze_kwargs,
        }
        result = self.contact_analyzer.analyze(topology, trajectory, **options)
        if result.scores is None or len(result.scores) != len(target_values):
            frames = 0 if result.scores is None else len(result.scores)
            raise ValueError(
                f"Number of frames ({frames}) does not match target values ({len(target_values)})"
            )
        self.trajectory_target_values = np.asarray(target_values)
        self.trajectory_target_type = target_type
        self.add_structure(
            "trajectory",
            topology=topology,
            trajectory=trajectory,
            contact_result=result,
            water_mode=water_mode,
            **analyze_kwargs,
        )

    def calculate_water_importance_scores(
        self,
        method: str = "auto",
        save_result: bool = False,
    ) -> Dict[str, float]:
        """Rank the trajectory's water contacts against its target.

        Only contacts that involve a water or water site are ranked. For a
        continuous target, ``method`` is ``"mutual_info"`` (``"auto"``) or
        ``"correlation"`` (Pearson r). For a categorical target with two
        states, it is ``"js_distance"`` (``"auto"``) or ``"mutual_info"``.
        Scores are keyed by interaction key token.
        """
        trajectory = self.trajectory_result
        if trajectory is None or self.trajectory_target_values is None:
            raise ValueError("No trajectory data available; call add_trajectory first")
        waters = trajectory.water_contacts()
        if not waters.interactions:
            scores = {}
        elif self.trajectory_target_type == "categorical":
            scores = self._state_importance(waters, method)
        else:
            scores = self._target_importance(waters, method, save_result)
        self.water_importance_scores = scores
        return scores

    def _target_importance(self, waters: ContactResult, method: str, save_result: bool) -> Dict[str, float]:
        self.regression_analyzer = RegressionAnalyzer(
            contact_result=waters,
            target_values=self.trajectory_target_values,
            scale_features=True,
        )
        if method == "correlation":
            self.regression_analyzer.calc_linear_correlation(save_result=save_result)
            return dict(self.regression_analyzer.linear_correlations)
        if method in {"auto", "mutual_info", "mi"}:
            self.regression_analyzer.calc_mutual_information(save_result=save_result)
            return dict(self.regression_analyzer.mutual_infos)
        raise ValueError("For a continuous target, method must be 'correlation' or 'mutual_info'")

    def _state_importance(self, waters: ContactResult, method: str) -> Dict[str, float]:
        states = split_by_labels(waters, self.trajectory_target_values)
        self.classification_analyzer = ClassificationAnalyzer(results=states, class_names=list(states))
        if method in {"auto", "js_distance", "js"}:
            return dict(self.classification_analyzer.calc_js_distances())
        if method in {"mutual_info", "mi"}:
            self.classification_analyzer.calc_mutual_information()
            return dict(self.classification_analyzer.mutual_infos)
        raise ValueError("For a categorical target, method must be 'js_distance' or 'mutual_info'")

    def importance_table(
        self, n: Optional[int] = None, merge_overlapping: bool = True
    ) -> pd.DataFrame:
        """The ``n`` most important water contacts (all with ``None``) as a ranked DataFrame.

        Same columns and merge rule as ``KIFNetwork.importance_table``,
        described in :mod:`kinship.analysis.importance_table`. Rows are ranked
        by the absolute score, and the signed Pearson r of
        ``method="correlation"`` is the ``correlation`` column. Water contacts
        are hydrogen bonds or metal coordination, so a residue–water pair
        rarely has two types, and merging seldom changes this table. Scores
        are calculated with ``method="auto"`` if none exist yet.
        """
        if not self.water_importance_scores:
            self.calculate_water_importance_scores()
        return build_importance_table(
            self.trajectory_result.water_contacts(),
            self.water_importance_scores,
            self.trajectory_target_values,
            self.trajectory_target_type,
            n=n,
            merge_overlapping=merge_overlapping,
        )

    def importance_to_csv(
        self, path: str, n: Optional[int] = None, merge_overlapping: bool = True
    ) -> None:
        """Write :meth:`importance_table` to ``path``, values to four decimal places."""
        table = self.importance_table(n=n, merge_overlapping=merge_overlapping)
        table.to_csv(path, index=False, float_format="%.4f")

    def to_networkx(self):
        """Return an undirected water-aware graph."""
        return build_water_graph(self.interactions)

    def get_water_interaction_counts(self, selection: str = "all") -> Dict[str, int]:
        return interaction_counts(self.interactions, selection)

    def get_per_residue_hydration(self, selection: str = "all") -> Dict[str, Dict[str, float]]:
        scores = self.trajectory_result.scores if self.trajectory_result is not None else self.scores
        return per_residue_hydration(self.interactions, scores, selection)

    def summarize_water_network(self, selection: str = "all") -> WaterAnalysisSummary:
        scores = self.trajectory_result.scores if self.trajectory_result is not None else self.scores
        self.analysis_result = network_summary(self.interactions, scores, selection)
        return self.analysis_result

    def analyze(self) -> Dict[str, Any]:
        """Return generic and WatCon-specific network statistics."""
        generic = super().analyze()
        summary = self.summarize_water_network()
        generic.update(
            {
                "water_interaction_counts": dict(summary.interaction_counts),
                "graph_density": summary.graph_density,
                "characteristic_path_length": summary.characteristic_path_length,
                "entropy": summary.entropy,
                "component_sizes": summary.component_sizes,
                "per_residue_hydration": dict(summary.per_residue_hydration),
            }
        )
        static_coordinates = {
            source_id: coordinates
            for source_id, coordinates in self.water_coordinates.items()
            if source_id != "trajectory"
        }
        if static_coordinates:
            spatial = self.analyze_spatial_conservation()
            generic["water_conservation"] = {
                "n_sites": len(spatial.sites),
                "commonality": dict(spatial.commonality),
                "n_conserved_edges": len(spatial.conserved_edges),
            }
        return generic

    def analyze_spatial_conservation(
        self,
        *,
        coordinates_by_structure: Optional[Mapping[str, np.ndarray]] = None,
        site_cutoff: float = 1.5,
        min_conservation: Optional[float] = None,
        local_density_radius: Optional[float] = 6.0,
        transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
        min_samples: int = 10,
        match_residues: bool = True,
    ) -> WaterCommonalityResult:
        """Calculate shared water sites, commonality, and conserved edges.

        Structures with topologies are superposed onto the first one unless
        ``transforms`` is given. With ``match_residues``, a protein residue in
        a residue-water edge is named by the reference residue it pairs with
        in that superposition (by number when the structures share
        numbering, otherwise by sequence alignment), so homologs and point
        mutants share edges. ``match_residues=False`` compares residues by
        name, number and chain.
        """
        threshold = self.conserved_threshold if min_conservation is None else min_conservation
        if transforms is None and coordinates_by_structure is not None:
            transforms = {}  # coordinates passed in are already in one frame
        coordinates = dict(coordinates_by_structure or self.water_coordinates) or None
        self.commonality_result = spatial_conservation(
            {
                source_id: interactions
                for source_id, interactions in self.structures.items()
                if source_id != "trajectory"
            },
            self.structure_topologies,
            coordinates_by_structure=(
                {source_id: values for source_id, values in coordinates.items() if source_id != "trajectory"}
                if coordinates
                else None
            ),
            transforms=transforms,
            match_residues=match_residues,
            site_cutoff=site_cutoff,
            min_conservation=threshold,
            local_density_radius=local_density_radius,
            min_samples=min_samples,
        )
        self.shared_sites = dict(self.commonality_result.sites)
        self.water_conservation_scores = {
            str(site_id): score
            for site_id, score in self.commonality_result.site_conservation.items()
        }
        self.water_conserved_interactions = self.commonality_result.conserved_edges
        return self.commonality_result

    def find_conserved_water_sites(
        self,
        min_conservation: Optional[float] = None,
        **options,
    ) -> Dict[int, WaterSite]:
        """Water sites with a water in at least ``min_conservation`` of the structures.

        ``options`` go to :meth:`analyze_spatial_conservation`, for example
        ``min_samples`` or ``site_cutoff``.
        """
        result = self.analyze_spatial_conservation(min_conservation=min_conservation, **options)
        threshold = self.conserved_threshold if min_conservation is None else min_conservation
        return {
            site_id: site
            for site_id, site in result.sites.items()
            if site.occupancy >= threshold
        }

    def find_conserved_water_interactions(
        self,
        min_conservation: Optional[float] = None,
        **options,
    ) -> tuple[tuple, ...]:
        """Residue–site and site–site edges in at least ``min_conservation`` of the structures.

        ``options`` go to :meth:`analyze_spatial_conservation`, for example
        ``min_samples`` or ``site_cutoff``.
        """
        return self.analyze_spatial_conservation(
            min_conservation=min_conservation, **options
        ).conserved_edges

    def find_conserved_interactions(
        self,
        min_conservation: Optional[float] = None,
        **options,
    ) -> tuple[tuple, ...]:
        """Same as :meth:`find_conserved_water_interactions`."""
        return self.find_conserved_water_interactions(min_conservation, **options)

    def calculate_commonality(self, **kwargs) -> Dict[str, float]:
        return dict(self.analyze_spatial_conservation(**kwargs).commonality)

    def classify_water_geometry(
        self,
        reference1: np.ndarray,
        reference2: np.ndarray,
        *,
        structure_id: Optional[str] = None,
        cluster: bool = False,
        **cluster_kwargs,
    ) -> pd.DataFrame:
        """Calculate, and optionally cluster, two-angle water geometries."""
        structures = (
            {structure_id: self.structures[structure_id]}
            if structure_id is not None
            else self.structures
        )
        frames = [
            calculate_water_geometry(
                interactions,
                reference1,
                reference2,
                structure_id=name,
            )
            for name, interactions in structures.items()
        ]
        self.geometry_result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return (
            cluster_angle_pairs(self.geometry_result, **cluster_kwargs)
            if cluster
            else self.geometry_result
        )

    def visualize(
        self,
        output_path: str,
        *,
        min_score: float = 0.0,
        top_n: Optional[int] = None,
        merge_overlapping: bool = True,
        color_by_type: bool = True,
        ligand_color_by: str = "type",
    ) -> List[Path]:
        """Write water and solute contacts as dashes and endpoint spheres.

        Sizes follow water importance when ``calculate_water_importance_scores``
        has run, and occupancy otherwise. ``foo.pml`` writes
        ``visualization/foo_watcon_{importance,occupancy}_{interactions,residues}.pml``.

        ``top_n`` draws only the water contacts of the first ``top_n`` rows of
        :meth:`importance_table` (with the same ``merge_overlapping``), each
        contact as its own dash, and calculates importance first if needed.
        """
        from kinship.visualization.pymol_export import (
            residue_scores_from_interactions,
            write_dual_pymol,
        )

        drawn = self.interactions
        if top_n is not None:
            table = self.importance_table(n=top_n, merge_overlapping=merge_overlapping)
            tokens = set(member_tokens(table))
            drawn = [i for i in self.interactions if i.key.to_token() in tokens]
        scores = self.water_importance_scores or None
        # With importance, spheres follow the ranked (water) contacts only, so
        # importance and occupancy are not mixed on one sphere.
        sized = (
            [i for i in drawn if i.endpoint1.is_water or i.endpoint2.is_water]
            if scores
            else drawn
        )
        residue_scores = residue_scores_from_interactions(sized, scores)
        return write_dual_pymol(
            output_path,
            interactions=drawn,
            scores=scores,
            residue_scores=residue_scores,
            min_score=min_score,
            color_by_type=color_by_type,
            score_name=(
                "watcon_importance" if self.water_importance_scores else "watcon_occupancy"
            ),
            ligand_color_by=ligand_color_by,
        )
