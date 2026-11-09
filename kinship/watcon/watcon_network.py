"""WatCon orchestration built on KINSHIP contact and network primitives."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from kinship.analysis.regression import RegressionAnalyzer
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.contacts.contact_result import ContactResult, assign_ligand_trajectory_atoms
from kinship.contacts.detectors.base import Interaction
from kinship.core.kinship_network import KINSHIPNetwork
from kinship.scoring import WATCON_PRESET
from kinship.watcon.analysis import (
    build_water_graph,
    interaction_counts,
    is_water_name,
    network_summary,
    per_residue_hydration,
)
from kinship.watcon.conservation import analyze_conservation
from kinship.watcon.geometry import (
    classify_water_geometry as calculate_water_geometry,
    cluster_angle_pairs,
)
from kinship.watcon.models import (
    WaterAnalysisSummary,
    WaterCommonalityResult,
    WaterSite,
)

logger = logging.getLogger(__name__)


class WatConNetwork(KINSHIPNetwork):
    """Analyze individual-water and spatial water-site interaction networks."""

    def __init__(
        self,
        name: str = "WatConNetwork",
        contact_analyzer_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name)
        self.scoring_preset = WATCON_PRESET
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.conserved_threshold = 0.5
        self.water_coordinates: Dict[str, np.ndarray] = {}
        self.structure_topologies: Dict[str, str] = {}
        self.shared_sites: Dict[int, WaterSite] = {}
        self.trajectory_target_values: Optional[np.ndarray] = None
        self.regression_analyzer: Optional[RegressionAnalyzer] = None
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
        trajectory = self.trajectory_result
        if (
            self.regression_analyzer is not None
            and trajectory is not None
            and trajectory.scores is not None
        ):
            self.regression_analyzer = RegressionAnalyzer(
                contact_result=trajectory,
                target_values=self.trajectory_target_values,
                scale_features=True,
            )
        else:
            self.regression_analyzer = None

    def _contact_analysis_defaults(self) -> Dict[str, Any]:
        return {
            "include_waters": True,
            "water_mode": "individual",
            "fast": True,
        }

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

        if contact_result is None and topology is not None:
            options = {
                "fast": True,
                "include_waters": True,
                "water_mode": water_mode,
                "water_contacts_only": water_contacts_only,
                **analyze_kwargs,
            }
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
            from kinship.watcon.coordinates import extract_water_coordinates

            from kinship.contacts.constants import DEFAULT_WATER_NAMES
            from kinship.contacts.options import water_shell_clause
            from kinship.contacts.selections import LigandSpec

            universe = Universe(topology, trajectory) if trajectory else Universe(topology)
            ligand_selection = LigandSpec.parse(analyze_kwargs.get("ligands")).clause
            water_names = tuple(analyze_kwargs.get("water_names") or DEFAULT_WATER_NAMES)
            # Water heavy atoms in the shell, the same waters the analysis scored.
            water_limit = (
                f"resname {' '.join(water_names)} and not name H*"
                + water_shell_clause(analyze_kwargs.get("water_shell_radius", 8.0), ligand_selection)
            )
            reference = analyze_kwargs.get("active_region")
            if reference and analyze_kwargs.get("active_region_only", True):
                from kinship.contacts.fast.active_region import active_region_selections

                water_limit, _ = active_region_selections(
                    universe,
                    reference,
                    float(analyze_kwargs.get("active_region_radius", 8.0)),
                    use_com=bool(analyze_kwargs.get("active_region_com", False)),
                    water_names=water_names,
                    ligand_selection=ligand_selection,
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

        Takes the same options as :meth:`add_structure`, including
        ``water_contacts_only``.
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
        self.add_structure(
            "trajectory",
            topology=topology,
            trajectory=trajectory,
            contact_result=result,
            water_mode=water_mode,
            **analyze_kwargs,
        )
        self.regression_analyzer = RegressionAnalyzer(
            contact_result=result,
            target_values=target_values,
            scale_features=True,
        )

    def calculate_water_importance_scores(
        self,
        method: str = "auto",
        save_result: bool = False,
    ) -> Dict[str, float]:
        """Rank water interactions against a continuous trajectory target."""
        if self.regression_analyzer is None:
            raise ValueError("No trajectory data available; call add_trajectory first")
        method = "mutual_info" if method == "auto" else method
        if method == "correlation":
            self.regression_analyzer.calc_linear_correlation(save_result=save_result)
            result = self.regression_analyzer.linear_correlations
        elif method in {"mutual_info", "mi"}:
            self.regression_analyzer.calc_mutual_information(save_result=save_result)
            result = self.regression_analyzer.mutual_infos
        else:
            raise ValueError("method must be 'correlation' or 'mutual_info'")
        self.water_importance_scores = dict(result)
        return self.water_importance_scores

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
        coordinates = dict(coordinates_by_structure or self.water_coordinates)
        if not coordinates:
            coordinates = self._coordinates_from_interactions()
        coordinates = {
            source_id: values
            for source_id, values in coordinates.items()
            if source_id != "trajectory"
        }
        if transforms is None and coordinates_by_structure is None:
            transforms = self._superposition_transforms(coordinates)

        structures = {
            source_id: interactions
            for source_id, interactions in self.structures.items()
            if source_id in coordinates
        }
        self.commonality_result = analyze_conservation(
            coordinates,
            structures,
            site_cutoff=site_cutoff,
            min_conservation=threshold,
            local_density_radius=local_density_radius,
            transforms=transforms,
            min_samples=min_samples,
            residue_maps=self._residue_maps(coordinates) if match_residues else None,
        )
        self.shared_sites = dict(self.commonality_result.sites)
        self.water_conservation_scores = {
            str(site_id): score
            for site_id, score in self.commonality_result.site_conservation.items()
        }
        self.water_conserved_interactions = self.commonality_result.conserved_edges
        return self.commonality_result

    def _topology_ids(self, coordinates: Mapping[str, np.ndarray]) -> List[str]:
        """Structures with a topology; the first is the superposition reference."""
        return [
            source_id
            for source_id in coordinates
            if source_id in self.structure_topologies
        ]

    def _superposition_transforms(
        self,
        coordinates: Mapping[str, np.ndarray],
    ) -> Optional[Dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Superpose each static structure onto the first one that has a topology."""
        topology_ids = self._topology_ids(coordinates)
        if len(topology_ids) < 2:
            return None
        from kinship.alignment.structural import superposition_transform

        reference_id = topology_ids[0]
        reference_topology = self.structure_topologies[reference_id]
        transforms: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for source_id in topology_ids[1:]:
            transforms[source_id] = superposition_transform(
                reference_topology,
                self.structure_topologies[source_id],
            )
        return transforms

    def _residue_maps(self, coordinates: Mapping[str, np.ndarray]) -> Optional[Dict[str, Dict]]:
        """Per structure, protein residue → the reference residue it pairs with."""
        topology_ids = self._topology_ids(coordinates)
        if len(topology_ids) < 2:
            return None
        from kinship.alignment.structural import residue_correspondence

        reference_topology = self.structure_topologies[topology_ids[0]]
        return {
            source_id: residue_correspondence(reference_topology, self.structure_topologies[source_id])
            for source_id in topology_ids[1:]
        }

    def _coordinates_from_interactions(self) -> Dict[str, np.ndarray]:
        result: Dict[str, np.ndarray] = {}
        for structure, interactions in self.structures.items():
            values = []
            for interaction in interactions:
                for endpoint, is_water in (
                    (interaction.endpoint1.water_info, interaction.endpoint1.is_water),
                    (interaction.endpoint2.water_info, interaction.endpoint2.is_water),
                ):
                    if not is_water:
                        continue
                    coordinate = endpoint.get("coordinate", endpoint.get("coordinates", endpoint.get("center")))
                    if coordinate is not None:
                        values.append(np.asarray(coordinate, dtype=float))
            coordinates = np.asarray(values, dtype=float).reshape(-1, 3)
            result[structure] = (
                np.unique(coordinates, axis=0)
                if len(coordinates)
                else coordinates
            )
        return result

    def find_conserved_water_sites(
        self,
        min_conservation: Optional[float] = None,
    ) -> Dict[int, WaterSite]:
        result = self.analyze_spatial_conservation(min_conservation=min_conservation)
        threshold = self.conserved_threshold if min_conservation is None else min_conservation
        return {
            site_id: site
            for site_id, site in result.sites.items()
            if site.occupancy >= threshold
        }

    def find_conserved_water_interactions(
        self,
        min_conservation: Optional[float] = None,
    ) -> tuple[tuple, ...]:
        return self.analyze_spatial_conservation(
            min_conservation=min_conservation
        ).conserved_edges

    def find_conserved_interactions(
        self,
        min_conservation: Optional[float] = None,
    ) -> tuple[tuple, ...]:
        return self.find_conserved_water_interactions(min_conservation)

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

    def visualize(self, output_path: str, **kwargs) -> None:
        from kinship.visualization.pymol_export import (
            residue_scores_from_interactions,
            write_dual_pymol,
        )

        scores = self.water_importance_scores or None
        residue_scores = residue_scores_from_interactions(self.interactions, scores)
        if self.water_importance_scores:
            for interaction in self.interactions:
                for endpoint in (interaction.endpoint1, interaction.endpoint2):
                    if not endpoint.is_water:
                        continue
                    water_id = str(
                        endpoint.water_info.get(
                            "site_id",
                            endpoint.water_info.get("water_id", endpoint.number),
                        )
                    )
                    if water_id in self.water_importance_scores:
                        residue_scores[endpoint] = self.water_importance_scores[water_id]
        write_dual_pymol(
            output_path,
            interactions=self.interactions,
            scores=scores,
            residue_scores=residue_scores,
            min_score=kwargs.pop("min_score", 0.0),
            color_by_type=kwargs.pop("color_by_type", True),
            score_name=(
                "watcon_importance" if self.water_importance_scores else "watcon_occupancy"
            ),
            ligand_color_by=kwargs.pop("ligand_color_by", "type"),
        )

    def _interaction_to_contact(self, interaction: Interaction) -> Dict[str, Any]:
        contact = {
            "res1": interaction.endpoint1.number,
            "res2": interaction.endpoint2.number,
            "res1_name": interaction.endpoint1.name,
            "res2_name": interaction.endpoint2.name,
            "type": interaction.interaction_type.to_string(),
            "conservation_score": interaction.occupancy,
        }
        for endpoint in (interaction.endpoint1.water_info, interaction.endpoint2.water_info):
            water_id = endpoint.get("site_id", endpoint.get("water_id"))
            if water_id is not None and str(water_id) in self.water_importance_scores:
                contact["importance_score"] = self.water_importance_scores[str(water_id)]
        return contact
