"""
Main contact analyzer for KINSHIP.

Provides unified interface for contact analysis with both discrete and continuous scoring.
"""
import logging

from typing import List, Dict, Optional, Set, Tuple, Union, TYPE_CHECKING
import warnings
import numpy as np
import pandas as pd
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

if TYPE_CHECKING:
    from kinship.kin.kin_network import KINNetwork
    from kinship.kif.kif_network import KIFNetwork
    from kinship.watcon.watcon_network import WatConNetwork
    from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.scorers import Scorer, get_scorer
from kinship.contacts.detectors.base import Interaction, InteractionDetector
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.detectors.salt_bridge import SaltBridgeDetector
from kinship.contacts.detectors.hbond import HydrogenBondDetector
from kinship.contacts.detectors.hydrophobic import HydrophobicDetector
from kinship.contacts.detectors.pi_pi import PiPiDetector
from kinship.contacts.detectors.cation_pi import CationPiDetector
from kinship.contacts.detectors.vdw import VanDerWaalsDetector
from kinship.contacts.detectors.base_pair import BasePairDetector
from kinship.contacts.detectors.base_stacking import BaseStackingDetector
from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.contacts.fast.trajectory import analyze_trajectory_fast
from kinship.contacts.constants import *
from kinship.preparation.prep_topology import (
    assign_chain_ids,
    load_prepped_universe,
    needs_chain_assignment,
    prepped_pdb_path,
    prepped_pqr_path,
    universe_has_charges,
    write_prepped_pdb,
    write_prepped_pqr,
)

logger = logging.getLogger(__name__)


class ContactAnalyzer:
    """
    Unified contact analyzer for protein structures and trajectories.
    
    Supports both discrete (KIN-style) and continuous (KIF-style) scoring,
    with all 6 interaction types: salt bridges, hydrogen bonds, hydrophobic,
    pi-pi stacking, cation-pi, and van der Waals.
    
    Example:
        >>> analyzer = ContactAnalyzer(scoring="binary")
        >>> result = analyzer.analyze("structure.pdb")
        >>> print(result.n_interactions)
        
        >>> # With continuous scoring
        >>> analyzer = ContactAnalyzer(scoring="sigmoid")
        >>> result = analyzer.analyze("topology.pdb", "trajectory.xtc")
    
    Attributes:
        scorer: Scoring function (binary or sigmoid).
        interaction_types: Set of interaction types to detect.
        detectors: Dictionary of interaction detectors.
    """
    
    def __init__(
        self,
        scoring: Union[str, Scorer] = "binary",
        interaction_types: Optional[List[InteractionType]] = None,
        min_sequence_separation: int = MIN_SEQ_SEPARATION,
        max_ca_distance: float = MAX_CA_DIST, 
        **scorer_kwargs,
    ):
        """
        Initialize ContactAnalyzer.
        
        Args:
            scoring: Scoring type ('binary' or 'sigmoid') or Scorer instance.
            interaction_types: List of interaction types to detect (default: all).
            min_sequence_separation: Minimum residue separation (default: 3).
            max_ca_distance: Maximum CA-CA distance for pre-filtering (default: 20 Å).
            **scorer_kwargs: Additional arguments passed to scorer constructor.
        """

        # Set up scorer
        if isinstance(scoring, Scorer):
            self.scorer = scoring
  
        else:
            self.scorer = get_scorer(scoring, **scorer_kwargs)

        # Set up interaction types
        if interaction_types is None:
            self.interaction_types = set(InteractionType)
        else:
            self.interaction_types = set(interaction_types)
        
        self.min_sequence_separation = min_sequence_separation
        self.max_ca_distance = max_ca_distance
        
        # Initialize detectors
        self.detectors: Dict[InteractionType, InteractionDetector] = {}
        self._init_detectors()
    
    def _init_detectors(self):
        """Initialize interaction detectors for selected types."""
        detector_classes = {
            InteractionType.SALT_BRIDGE: SaltBridgeDetector,
            InteractionType.HBOND: HydrogenBondDetector,
            InteractionType.HYDROPHOBIC: HydrophobicDetector,
            InteractionType.PI_PI: PiPiDetector,
            InteractionType.CATION_PI: CationPiDetector,
            InteractionType.BASE_PAIR: BasePairDetector,
            InteractionType.BASE_STACKING: BaseStackingDetector,
            InteractionType.VDW: VanDerWaalsDetector,
        }
        
        for int_type in self.interaction_types:
            if int_type in detector_classes:
                self.detectors[int_type] = detector_classes[int_type]()
            else:
                warnings.warn(
                    f"Unknown interaction type: {int_type}, ignoring... "
                    f"Available types: {', '.join(str(k) for k in detector_classes)}"
                )
    
    def analyze(
        self,
        topology: str,
        trajectory: Optional[str] = None,
        first_res: Optional[int] = None,
        last_res: Optional[int] = None,
        stride: int = 1,
        fast: bool = True,
        ca_only: bool = True,
        include_waters: bool = False,
        water_mode: str = 'individual',
        solvate_protein: bool = True,
        solvate_radius: float = 8.0,
        water_names: Optional[Dict[str, str]] = DEFAULT_WATER_NAMES,
        n_jobs: int = 1,
        water_contacts_only: bool = False,
        active_region_reference: Optional[str] = None,
        active_region_radius: float = 8.0,
        active_region_com: bool = False,
        active_region_only: bool = True,
        water_density_threshold: float = 1.0,
        water_density_delta: float = 0.5,
        water_density_output: Optional[str] = "water_density",
        water_model: str = "TIP3P",
    ) -> ContactResult:
        """
        Analyze contacts in a structure or trajectory.
        
        Args:
            topology: Path to topology/structure file (PDB, GRO, etc.).
            trajectory: Optional path to trajectory file (XTC, DCD, etc.).
            first_res: First residue to analyze (default: first in structure).
            last_res: Last residue to analyze (default: last in structure).
            stride: Analyze every Nth frame (default: 1 = all frames).
            fast: Use fast vectorized analysis for trajectories (default: True).
                  The fast method computes H-bonds once upfront and uses
                  vectorized distance calculations. Much faster for large
                  trajectories but detects fewer interaction types
                  (salt bridge, hbond, hydrophobic, other).
            ca_only: Only use CA atoms/C4'/P atoms for detecting possible contacts.
                  By default with not include non-protein/nucleic acid atoms.
            include_waters: If True, include water–solute and water–water
                  hydrogen bonds. Honored by both the fast and detailed
                  detectors. Default False.
            water_mode: How to handle water atoms:
                  'individual': Each water is a separate atom group.
                  'clustered': Water atoms are grouped into site centroids.
                  Default 'individual'.
            solvate_protein: If True, only include for analysis atoms within a sphere of
                  radius solvate_radius centered on the protein's centroid.
                  Default True. Ignored if include_waters is False.
            solvate_radius: Radius of the sphere to solvate the protein with.
                  Default 8.0 Å.
            water_names: Names of water molecules to include.
                  Default is the set of all water names in DEFAULT_CHEMISTRY.
            n_jobs: Number of processes for trajectory frame scoring
                  (default: 1). Honored by both fast and detailed analysis.
                  Use a value > 1 to parallelize frames, or -1 for all CPUs.
                  Requires on-disk topology and trajectory files.
            water_contacts_only: If True, skip solute–solute pairs (protein–
                  protein, nucleic–nucleic, etc.). Water–water and water–
                  solute contacts (protein, nucleic acid, ligand, other)
                  are still detected.
            active_region_reference: MDAnalysis selection whose neighborhood
                  is analyzed (for example ``resname ATP``). The reference
                  is kept even when it is a ligand. None analyzes the
                  residue window instead of a sphere.
            active_region_radius: Sphere radius in Å around that reference.
                  Default 8.0.
            active_region_com: If True, the sphere is centered on the
                  reference center of mass from the current frame.
            active_region_only: If True and a reference is set, only that
                  sphere is scored. Default True.
            water_density_threshold: Minimum bulk-relative density for a
                  local maximum to become a clustered site. 1 is bulk water,
                  the same scale as the DX file. Default 1.0.
            water_density_delta: Density grid spacing in Å. Default 0.5.
            water_density_output: Stem for the clustered-mode density files
                  written in the working directory. Writes ``<stem>.dx`` and
                  hotspot ``<stem>.pdb``. Default ``water_density``. Pass
                  None to skip the files.
            water_model: Solvent model used to scale the density map to bulk
                  units (``TIP3P``, ``TIP4P``, ``SPC``, or ``water``). Default
                  ``TIP3P``. A warning is issued when this default is left
                  unchanged.
        Returns:
            ContactResult containing detected interactions and scores.
        """
        # Load structure/trajectory
        if trajectory:
            universe = Universe(topology, trajectory)
        else:
            universe = Universe(topology)

        return self._analyze_universe(
            universe,
            topology,
            first_res=first_res,
            last_res=last_res,
            stride=stride,
            fast=fast,
            ca_only=ca_only,
            include_waters=include_waters,
            water_mode=water_mode,
            solvate_protein=solvate_protein,
            solvate_radius=solvate_radius,
            water_names=water_names,
            n_jobs=n_jobs,
            trajectory_file=trajectory,
            water_contacts_only=water_contacts_only,
            active_region_reference=active_region_reference,
            active_region_radius=active_region_radius,
            active_region_com=active_region_com,
            active_region_only=active_region_only,
            water_density_threshold=water_density_threshold,
            water_density_delta=water_density_delta,
            water_density_output=water_density_output,
            water_model=water_model,
        )

    def analyze_collection(self, inputs, mapping_strategy=None, **options):
        """Prepare and analyze one or more static structures/trajectories."""
        from kinship.contacts.contact_result import ContactResultCollection
        from kinship.preparation import InputCollection, PreparationPipeline, PreparedDataset

        prepared = (
            inputs
            if isinstance(inputs, PreparedDataset)
            else PreparationPipeline().prepare(
                inputs if isinstance(inputs, InputCollection) else InputCollection.from_sources(inputs),
                mapping_strategy=mapping_strategy,
            )
        )
        results = {
            item.source.source_id: self._analyze_universe(
                item.universe,
                item.source.topology,
                trajectory_file=item.source.trajectory,
                **options,
            )
            for item in prepared
        }
        return ContactResultCollection(results, prepared)

    def _analyze_universe(
        self,
        universe: Universe,
        source_file: str,
        first_res: Optional[int] = None,
        last_res: Optional[int] = None,
        stride: int = 1,
        fast: bool = True,
        ca_only: bool = False,
        include_waters: bool = False,
        water_mode: str = "individual",
        solvate_protein: bool = True,
        solvate_radius: float = 8.0,
        water_names=DEFAULT_WATER_NAMES,
        n_jobs: int = 1,
        trajectory_file: Optional[str] = None,
        water_contacts_only: bool = False,
        active_region_reference: Optional[str] = None,
        active_region_radius: float = 8.0,
        active_region_com: bool = False,
        active_region_only: bool = True,
        water_density_threshold: float = 1.0,
        water_density_delta: float = 0.5,
        water_density_output: Optional[str] = "water_density",
        water_model: str = "TIP3P",
    ) -> ContactResult:
        if water_mode not in ['clustered', 'individual']:
            raise ValueError("water_mode selection is invalid. Valid options are 'clustered' or 'individual'.")

        prepped_pdb = None
        if needs_chain_assignment(universe):
            assign_chain_ids(universe)
            # PDB drops charges. Fast trajectory analysis needs them, so write PQR
            # when the original topology (prmtop, psf, …) already had charges.
            write_pqr = (
                fast
                and len(universe.trajectory) > 1
                and universe_has_charges(universe)
            )
            if write_pqr:
                prepped_pdb = prepped_pqr_path(source_file)
                write_prepped_pqr(universe, prepped_pdb)
            else:
                prepped_pdb = prepped_pdb_path(source_file)
                write_prepped_pdb(universe, prepped_pdb)
            logger.info("Assigned missing chainIDs and wrote %s", prepped_pdb)
            universe = load_prepped_universe(prepped_pdb, trajectory_file)

        # Determine residue range
        all_resids = universe.residues.resids
        if first_res is None:
            first_res = int(all_resids.min())
        if last_res is None:
            last_res = int(all_resids.max())

        # Analyze frames
        n_frames = len(universe.trajectory)
        contains_nucleic_acid = any(
            DEFAULT_CHEMISTRY.kind_for(name) == MoleculeKind.NUCLEIC_ACID
            for name in universe.residues.resnames
        )
        if n_frames > 1 and fast and contains_nucleic_acid:
            warnings.warn(
                "Fast nucleic-acid chemistry is not yet implemented; using detailed detectors.",
                UserWarning,
            )
            fast = False
        
        if n_frames == 1:
            result = self._analyze_single_frame(
                universe, first_res, last_res, source_file, water_names,
                ca_only=ca_only,
                include_waters=include_waters,
                water_contacts_only=water_contacts_only,
            )
        elif fast:
            # Check if we have a universe with charge information. If not, raise error now before MDAnalysis can.
            if not hasattr(universe.atoms, 'charges'):
                raise ValueError("Fast trajectory analysis requires a universe with charge information. Either use a topology "
                "file with charges (prmtop, tpr, pqr, psf, parm7, mol2) or use fast=False to use the detailed contact analysis.")
            result = analyze_trajectory_fast(
                self,
                universe,
                first_res,
                last_res,
                source_file,
                stride,
                include_waters,
                water_mode,
                solvate_protein,
                solvate_radius,
                water_names,
                n_jobs=n_jobs,
                topology=prepped_pdb or source_file,
                trajectory_file=trajectory_file,
                active_region_reference=active_region_reference,
                active_region_radius=active_region_radius,
                active_region_com=active_region_com,
                active_region_only=active_region_only,
                water_density_threshold=water_density_threshold,
                water_density_delta=water_density_delta,
                water_density_output=water_density_output,
                water_model=water_model,
            )
        else:
            result = self._analyze_trajectory(
                universe, first_res, last_res, source_file, stride, water_names,
                ca_only, solvate_protein, solvate_radius,
                include_waters=include_waters,
                n_jobs=n_jobs,
                trajectory_file=trajectory_file,
                topology=prepped_pdb or source_file,
                water_contacts_only=water_contacts_only,
            )
        if prepped_pdb:
            result.metadata["prepped_pdb"] = prepped_pdb
        return result
    
    def _build_individual_water_ranges(
        self, residue_ranges, water_resids_frame, protein_offset
    ):
        """Compatibility delegate for individual-water atom ranges."""
        from kinship.contacts.fast.water import build_individual_water_ranges

        return build_individual_water_ranges(
            residue_ranges, water_resids_frame, protein_offset
        )

    def _build_clustered_water_ranges(
        self,
        residue_ranges,
        water_positions,
        water_resids_frame,
        protein_offset,
        site_centroids,
        cutoff,
    ):
        """Compatibility delegate for clustered-water atom ranges."""
        from kinship.contacts.fast.water import build_clustered_water_ranges

        return build_clustered_water_ranges(
            residue_ranges,
            water_positions,
            water_resids_frame,
            protein_offset,
            site_centroids,
            cutoff,
        )

    def _analyze_single_frame(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        source_file: str,
        water_names: dict = None,
        ca_only: bool = False,
        solvate_protein: bool = False,
        solvate_radius: float = 8.0,
        include_waters: bool = False,
        water_contacts_only: bool = False,
    ) -> ContactResult:
        """Analyze a single frame/structure."""
        all_interactions = self._contacts_on_current_frame(
            universe,
            first_res,
            last_res,
            water_names,
            ca_only,
            solvate_protein,
            solvate_radius,
            include_waters,
            water_contacts_only=water_contacts_only,
        )
        logger.debug(f"Num interactions {len(all_interactions)}")
        self._annotate_interaction_endpoints(all_interactions, universe, water_names)
        return ContactResult(
            interactions=all_interactions,
            scores=None,
            scoring_type=self.scorer.name,
            source_file=source_file,
            metadata={
                "first_res": first_res,
                "last_res": last_res,
            },
        )
    
    def _analyze_trajectory(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        source_file: str,
        stride: int = 1,
        water_names: dict = None,
        ca_only: bool = True,
        solvate_protein: bool = True,
        solvate_radius: float = 8.0,
        include_waters: bool = False,
        n_jobs: int = 1,
        trajectory_file: Optional[str] = None,
        topology: Optional[str] = None,
        water_contacts_only: bool = False,
    ) -> ContactResult:
        """Analyze multiple frames in a trajectory (slow, detailed method)."""
        n_frames = len(universe.trajectory)
        
        if include_waters is False:
            solvate_protein = False

        frame_indices = [idx for idx in range(n_frames) if idx % stride == 0]
        frame_kwargs = dict(
            first_res=first_res,
            last_res=last_res,
            water_names=water_names,
            ca_only=ca_only,
            solvate_protein=solvate_protein,
            solvate_radius=solvate_radius,
            include_waters=include_waters,
            water_contacts_only=water_contacts_only,
        )
        if n_jobs != 1 and len(frame_indices) > 1:
            all_interactions_by_frame = self._contacts_on_trajectory_parallel(
                universe,
                topology or source_file,
                trajectory_file,
                frame_indices,
                n_jobs,
                frame_kwargs,
            )
        else:
            all_interactions_by_frame = []
            for idx in frame_indices:
                universe.trajectory[idx]
                frame_interactions = self._contacts_on_current_frame(universe, **frame_kwargs)
                all_interactions_by_frame.append(frame_interactions)
                logger.debug(f"Num interactions {len(frame_interactions)}")
        # Combine interactions from all frames
        unique_interactions = self._get_unique_interactions(all_interactions_by_frame)
        
        # Build score matrix
        scores_data = {}
        for interaction in unique_interactions:
            label = interaction.key.to_token()
            scores_data[label] = []
            
            for frame_interactions in all_interactions_by_frame:
                found = any(i.key == interaction.key for i in frame_interactions)
                scores_data[label].append(1.0 if found else 0.0)
        
        scores_df = pd.DataFrame(scores_data)
        self._annotate_interaction_endpoints(unique_interactions, universe, water_names)

        return ContactResult(
            interactions=list(unique_interactions),
            scores=scores_df,
            scoring_type=self.scorer.name,
            source_file=source_file,
            metadata={
                "first_res": first_res,
                "last_res": last_res,
                "n_frames": n_frames,
                "stride": stride,
                "frames_analyzed": len(all_interactions_by_frame),
                "n_jobs": n_jobs,
            },
        )

    def _contacts_on_current_frame(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        water_names,
        ca_only: bool,
        solvate_protein: bool,
        solvate_radius: float,
        include_waters: bool,
        water_contacts_only: bool = False,
    ) -> List[Interaction]:
        """Detect contacts in the universe's current frame."""
        if water_contacts_only and include_waters:
            return self._detect_all_water_contacts(
                universe, water_names, solvate_protein, solvate_radius
            )
        if solvate_protein:
            available_residues = universe.select_atoms(
                f"sphzone {solvate_radius} protein"
            ).residues.resids
        else:
            available_residues = range(first_res, last_res + 1)
        available_residues = self._filter_available_residues(
            universe, available_residues, include_waters, water_names
        )
        residue_pairs = self._get_candidate_pairs(
            universe, available_residues, ca_only, water_names, include_waters,
            water_contacts_only=water_contacts_only,
        )
        logger.debug(f"residue pairs: {len(residue_pairs)}")
        frame_interactions = []
        for res1, chain1, res2, chain2, label in residue_pairs:
            if label == "WAT":
                if not include_waters:
                    continue
                interactions = self._detect_water_interactions(
                    res1, res2, universe, chain1, chain2
                )
            else:
                interactions = self._detect_interactions(
                    res1, res2, universe, chain1, chain2
                )
            frame_interactions.extend(interactions)
        return frame_interactions

    def _detect_all_water_contacts(
        self,
        universe: Universe,
        water_names,
        solvate_protein: bool,
        solvate_radius: float,
        cutoff: float = 3.5,
    ) -> List[Interaction]:
        """Find water H-bonds with one neighbor search (X-ray friendly, no hydrogens)."""
        from scipy.spatial import cKDTree

        names = " ".join(set(water_names or DEFAULT_WATER_NAMES))
        waters = universe.select_atoms(f"resname {names} and name O*")
        if solvate_protein and len(waters):
            waters = waters.select_atoms(f"sphzone {solvate_radius} protein")
        if len(waters) == 0:
            return []
        from kinship.contacts.fast.active_region import (
            abort_if_too_many_waters,
            water_molecule_count,
        )

        abort_if_too_many_waters(water_molecule_count(waters))

        solute = universe.select_atoms(
            f"(not resname {names}) and (name {' '.join(POLAR_ATOM_NAMES)}) and not name H*"
        )
        interactions = []
        seen = set()

        def _chain(atom) -> str:
            return str(getattr(atom, "chainID", "") or "")

        def _part(atom) -> str:
            if atom.name in {"N", "O", "OXT", "C4'", "C4*", "P"}:
                return "mc"
            return "sc"

        def _add(atom_a, atom_b, dist: float) -> None:
            key = tuple(sorted((
                (int(atom_a.resid), _chain(atom_a)),
                (int(atom_b.resid), _chain(atom_b)),
            )))
            if key in seen or key[0] == key[1]:
                return
            seen.add(key)
            interactions.append(Interaction(
                Endpoint.from_residue(
                    atom_a.resname, int(atom_a.resid), chain=_chain(atom_a), part=_part(atom_a)
                ),
                Endpoint.from_residue(
                    atom_b.resname, int(atom_b.resid), chain=_chain(atom_b), part=_part(atom_b)
                ),
                InteractionType.HBOND,
                distance=float(dist),
            ))

        if len(solute):
            neighbors = cKDTree(solute.positions).query_ball_point(waters.positions, cutoff)
            for water_index, solute_indices in enumerate(neighbors):
                water = waters[water_index]
                for solute_index in solute_indices:
                    partner = solute[solute_index]
                    dist = float(np.linalg.norm(water.position - partner.position))
                    _add(water, partner, dist)

        if len(waters) > 1:
            neighbors = cKDTree(waters.positions).query_ball_point(waters.positions, cutoff)
            for first, seconds in enumerate(neighbors):
                for second in seconds:
                    if second <= first:
                        continue
                    dist = float(np.linalg.norm(waters[first].position - waters[second].position))
                    _add(waters[first], waters[second], dist)
        return interactions

    def _contacts_on_trajectory_parallel(
        self,
        universe: Universe,
        topology: str,
        trajectory_file: Optional[str],
        frame_indices: List[int],
        n_jobs: int,
        frame_kwargs: dict,
    ) -> List[List[Interaction]]:
        """Analyze frames in parallel. Each worker loads its own Universe."""
        from MDAnalysis.coordinates.memory import MemoryReader

        trajectory = trajectory_file or getattr(universe.trajectory, "filename", None)
        if isinstance(trajectory, (list, tuple)):
            trajectory = trajectory[0] if trajectory else None
        if isinstance(trajectory, bytes):
            trajectory = trajectory.decode()
        if not topology or isinstance(universe.trajectory, MemoryReader):
            if n_jobs != 1:
                warnings.warn(
                    "n_jobs>1 needs on-disk topology/trajectory files; running sequentially.",
                    UserWarning,
                )
            results = []
            for idx in frame_indices:
                universe.trajectory[idx]
                results.append(self._contacts_on_current_frame(universe, **frame_kwargs))
            return results

        logger.info(
            "Detailed trajectory analysis using %s process(es) over %s frames",
            n_jobs,
            len(frame_indices),
        )
        from kinship.contacts.fast.parallel import run_parallel

        return run_parallel(
            [
                (
                    _contacts_on_trajectory_frame,
                    (self, topology, trajectory, idx, frame_kwargs),
                )
                for idx in frame_indices
            ],
            n_jobs,
        )

    def _determine_hbond_pairs_fast(self, universe: Universe, stride: int = 1, n_jobs: int = 1):
        """Compatibility delegate for fast protein H-bond indexing."""
        from kinship.contacts.fast.hbonds import determine_hbond_pairs

        return determine_hbond_pairs(universe, stride, n_jobs=n_jobs)

    def _determine_water_region_hbond_pairs(
        self,
        universe: Universe,
        water_names,
        solvate_protein: bool,
        stride: int = 1,
        solvate_radius: float = 8.0,
        n_jobs: int = 1,
    ):
        """Compatibility delegate for water-region H-bond indexing."""
        from kinship.contacts.fast.hbonds import determine_water_region_hbond_pairs

        return determine_water_region_hbond_pairs(
            universe, water_names, solvate_protein, stride, solvate_radius, n_jobs=n_jobs
        )

    def _determine_interaction_type_fast(
        self,
        res1_id: int,
        res2_id: int,
        res1_name: str,
        res2_name: str,
        hbond_pairs: Set[Tuple[int, int]],
    ) -> InteractionType:
        """Determine interaction type for a residue pair (fast method)."""
        from kinship.contacts.fast import classify_fast_pair
        return classify_fast_pair(res1_id, res2_id, res1_name, res2_name, hbond_pairs)
    
    def _score_residue_contact(
        self, 
        res_res_dists: np.ndarray, 
        dist_cut: float = 6.0
    ) -> float:
        """
        Score the "strength" of a pair of residues based on their atomic distances.
        
        Uses the PyContact sigmoid scoring function.
        """
        from kinship.contacts.fast import score_residue_distances
        return score_residue_distances(res_res_dists, self.scorer, dist_cut)
    
    def _filter_available_residues(
        self,
        universe: Universe,
        residues,
        include_waters: bool,
        water_names,
    ) -> List[int]:
        """Drop waters (unless requested) and single-atom ion residues."""
        names = set(water_names or DEFAULT_WATER_NAMES)
        resids = [int(resid) for resid in residues]
        ion_resids = {
            int(residue.resid)
            for residue in universe.residues
            if len(residue.atoms) == 1 and residue.resname not in names
        }
        resids = [resid for resid in resids if resid not in ion_resids]
        if include_waters:
            return resids
        water_resids = set(
            universe.select_atoms(f"resname {' '.join(names)}").residues.resids
        )
        return [resid for resid in resids if resid not in water_resids]

    def _get_candidate_pairs(
        self,
        universe: Universe,
        residues: list,
        ca_only: bool,
        water_names: dict,
        include_waters: bool = False,
        water_contacts_only: bool = False,
    ) -> List[Tuple[int, str, int, str, str]]:
        """Get candidate residue pairs based on representative-atom distance."""
        water_names = set(water_names or DEFAULT_WATER_NAMES)
        if not residues:
            return []
        selection = f"resid {' '.join(map(str, residues))}"
        if ca_only:
            # Polymer: one representative atom. Ligands/other: all heavy atoms
            # so water–ligand contacts are not dropped by the CA/C4'/P filter.
            polymer = f"(name CA C4' C4* P O OW) and {selection}"
            if include_waters:
                other = f"(not protein and not nucleic and not name H*) and {selection}"
                ag_atoms = universe.select_atoms(f"({polymer}) or ({other})")
            else:
                ag_atoms = universe.select_atoms(polymer)
        else:
            ag_atoms = universe.select_atoms(
                f"not name H* and {selection}"
            )

        if len(ag_atoms) == 0:
            return []
        if include_waters:
            from kinship.contacts.fast.active_region import (
                abort_if_too_many_waters,
                water_molecule_count,
            )

            water_atoms = ag_atoms.select_atoms(
                f"resname {' '.join(water_names)}"
            )
            abort_if_too_many_waters(water_molecule_count(water_atoms))
        logger.debug(f"Selected {len(ag_atoms)} atoms for candidate pair analysis")

        # Calculate atom distances
        ag_dists = distance_array(ag_atoms.positions, ag_atoms.positions)
        
        # Get residue numbers
        ag_resids = ag_atoms.resids
        ag_resnames = ag_atoms.resnames
        ag_chains = [
            str(getattr(atom, "chainID", "") or "")
            for atom in ag_atoms
        ]

        # Find pairs within distance cutoff and sequence separation
        pairs = set()
        n_residues = len(ag_resids)
        for i in range(n_residues):
            for j in range(i + 1, n_residues):
                res1, res2 = int(ag_resids[i]), int(ag_resids[j])
                chain1, chain2 = ag_chains[i], ag_chains[j]
                if (res1, chain1) == (res2, chain2):
                    continue
                
                res1_is_water = ag_resnames[i] in water_names
                res2_is_water = ag_resnames[j] in water_names
                first_kind = DEFAULT_CHEMISTRY.kind_for(ag_resnames[i])
                second_kind = DEFAULT_CHEMISTRY.kind_for(ag_resnames[j])
                # Protein sequence separation is meaningful only within one chain.
                if (
                    first_kind == MoleculeKind.PROTEIN
                    and second_kind == MoleculeKind.PROTEIN
                    and chain1 == chain2
                    and abs(res2 - res1) < self.min_sequence_separation
                ):
                    continue
                
                # Check CA distance
                if ag_dists[i, j] > self.max_ca_distance:
                    continue
                if res1_is_water or res2_is_water:
                    if not include_waters:
                        continue
                    # Water contacts use the H-bond detector only.
                    label = "WAT"
                elif water_contacts_only:
                    continue
                else:
                    label = "PROT"
                first, second = ((res1, chain1), (res2, chain2))
                if first > second:
                    first, second = second, first
                pair = (first[0], first[1], second[0], second[1], label)
                
                pairs.add(pair)
        return sorted(pairs)
    
    def _detect_interactions(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> List[Interaction]:
        """Detect all interactions between two residues."""
        interactions = []
        found_specific = False
        
        # Priority order for detection (VDW is fallback)
        priority_order = [
            InteractionType.BASE_PAIR,
            InteractionType.BASE_STACKING,
            InteractionType.SALT_BRIDGE,
            InteractionType.HBOND,
            InteractionType.CATION_PI,
            InteractionType.PI_PI,
            InteractionType.HYDROPHOBIC,
        ]
        
        for int_type in priority_order:
            if int_type not in self.detectors:
                continue
            
            detector = self.detectors[int_type]
            result = detector.detect(
                res1_num, res2_num, universe, chain1=chain1, chain2=chain2
            )
            
            if result:
                interactions.extend(result)
                found_specific = True
        
        # VDW as fallback if no specific interactions found
        if not found_specific and InteractionType.VDW in self.detectors:
            vdw_detector = self.detectors[InteractionType.VDW]
            result = vdw_detector.detect(
                res1_num, res2_num, universe, chain1=chain1, chain2=chain2
            )
            if result:
                interactions.extend(result)
        
        return interactions
    
    def _detect_water_interactions(
            self,
            res1_num: int,  
            res2_num: int,
            universe: Universe,
            chain1: str = "",
            chain2: str = "",
    ) -> List[Interaction]:
        """
        Compute contacts between two residues across trajectory.
        
        Args:
            universe: MDAnalysis Universe
            res1_num: First residue number
            res2_num: Second residue number
            
        Returns:
            List of Contact objects (0 or 1 contact per pair)
        """
        interactions = []
        if InteractionType.HBOND not in self.detectors:
            return []
        
        detector = self.detectors[InteractionType.HBOND]
        result = detector.detect(
            res1_num, res2_num, universe, chain1=chain1, chain2=chain2
        )

        if result:
            interactions.extend(result)

        return interactions

    @staticmethod
    def _annotate_interaction_endpoints(
        interactions,
        universe: Universe,
        water_names,
    ) -> None:
        """Attach chain, coordinate, and water identity metadata."""
        from dataclasses import replace
        from kinship.core.endpoints import MoleculeKind

        water_names = set(water_names or DEFAULT_WATER_NAMES)
        from kinship.contacts.detectors.base import residue_atom_selection

        for interaction in interactions:
            for endpoint_index in (1, 2):
                endpoint = getattr(interaction, f"endpoint{endpoint_index}")
                resid = endpoint.number
                resname = endpoint.name
                atoms = universe.select_atoms(residue_atom_selection(resid, endpoint.chain, universe))
                if not len(atoms):
                    atoms = universe.select_atoms(f"resid {resid}")
                if not len(atoms):
                    continue
                chain_id = endpoint.chain or str(
                    getattr(atoms[0], "chainID", "") or ""
                )
                is_water = resname in water_names
                if is_water:
                    preferred = atoms.select_atoms("name O*")
                elif endpoint.kind == MoleculeKind.NUCLEIC_ACID:
                    preferred = atoms.select_atoms("name C4' or name P")
                else:
                    preferred = atoms.select_atoms("name CA")
                if len(preferred) == 0:
                    preferred = atoms.select_atoms("not name H*")
                coordinate = endpoint.coordinate
                if len(preferred) and coordinate is None:
                    coordinate = tuple(float(value) for value in preferred[0].position)
                info = dict(endpoint.attributes)
                if is_water:
                    info.setdefault("water_id", int(resid))
                setattr(
                    interaction,
                    f"endpoint{endpoint_index}",
                    replace(
                        endpoint,
                        kind=MoleculeKind.WATER if is_water else endpoint.kind,
                        chain=chain_id,
                        coordinate=coordinate,
                        attributes=info,
                    ),
                )


    def _get_unique_interactions(
        self,
        all_frame_interactions: List[List[Interaction]],
    ) -> Set[Interaction]:
        """Get unique interactions across all frames."""
        unique = set()
        for frame_interactions in all_frame_interactions:
            for interaction in frame_interactions:
                unique.add(interaction)
        return unique
    
    def analyze_complex(
        self,
        topology: str,
        ligand_resname: str,
        trajectory: Optional[str] = None,
        ligand_analyzer: Optional["LigandInteractionAnalyzer"] = None,
        apnet_model_dir: Optional[str] = None,
        ligand_resnum: int = 9999,
        min_ligand_energy: float = -0.5,
        **kwargs,
    ) -> ContactResult:
        """
        Analyze both protein-protein and protein-ligand contacts in a complex.
        
        This method creates a unified ContactResult containing both PP and PL
        interactions, enabling KIN/KIF analysis on the complete interaction
        network including ligand contacts.
        
        Args:
            topology: Path to topology/structure file (PDB, GRO, etc.).
            ligand_resname: Residue name of the ligand (e.g., "LIG", "ATP").
            trajectory: Optional path to trajectory file.
            ligand_analyzer: Pre-configured LigandInteractionAnalyzer.
                            If None, will create one using apnet_model_dir.
            apnet_model_dir: Path to AP-Net models (required if ligand_analyzer is None).
            ligand_resnum: Residue number to assign to ligand for contact labeling.
            min_ligand_energy: Minimum energy threshold for ligand contacts.
            **kwargs: Additional arguments passed to analyze().
            
        Returns:
            ContactResult with both PP and PL contacts merged.
            
        Example:
            >>> # Analyze bound complex
            >>> analyzer = ContactAnalyzer(scoring="sigmoid")
            >>> bound = analyzer.analyze_complex(
            ...     "complex.pdb",
            ...     ligand_resname="LIG",
            ...     apnet_model_dir="/path/to/apnet/models"
            ... )
            >>> 
            >>> # Analyze apo structure
            >>> apo = analyzer.analyze("apo.pdb")
            >>> 
            >>> # Classification: what contacts distinguish bound vs apo?
            >>> from kinship.analysis import ClassificationAnalyzer
            >>> classifier = ClassificationAnalyzer(
            ...     results={"bound": bound, "apo": apo},
            ...     class_names=["bound", "apo"]
            ... )
            >>> top_discriminating = classifier.get_top_interactions(10)
            >>> # This can identify key ligand contacts!
            
        Note:
            For trajectory analysis, ligand contacts are currently analyzed
            only for the first frame. Full trajectory ligand analysis is
            planned for a future release.
        """
        # Analyze protein-protein contacts
        pp_result = self.analyze(topology, trajectory, **kwargs)
        
        # Create or validate ligand analyzer
        if ligand_analyzer is None:
            if apnet_model_dir is None:
                raise ValueError(
                    "Either ligand_analyzer or apnet_model_dir must be provided "
                    "for ligand contact analysis."
                )
            from kinship.ligand import LigandInteractionAnalyzer
            ligand_analyzer = LigandInteractionAnalyzer(
                apnet_model_dir=apnet_model_dir,
            )
        
        # Analyze protein-ligand contacts
        try:
            lig_result = ligand_analyzer.analyze_pdb(
                topology,
                ligand_resname=ligand_resname,
            )
            
            # Convert to ContactResult format
            pl_result = lig_result.to_contact_result(
                ligand_resnum=ligand_resnum,
                min_energy=min_ligand_energy,
            )
            
            # Merge PP and PL contacts
            merged = pp_result.merge(pl_result, name=f"{topology}_complex")
            merged.metadata['ligand_resname'] = ligand_resname
            merged.metadata['ligand_total_energy'] = lig_result.total_energy
            merged.metadata['n_ligand_contacts'] = pl_result.n_interactions
            
            print(f"Merged {pp_result.n_interactions} PP contacts with "
                  f"{pl_result.n_interactions} PL contacts")
            
            return merged
            
        except Exception as e:
            warnings.warn(
                f"Ligand analysis failed: {e}. "
                f"Returning protein-only contacts."
            )
            return pp_result


def _contacts_on_trajectory_frame(
    analyzer: "ContactAnalyzer",
    topology: str,
    trajectory: Optional[str],
    frame_idx: int,
    frame_kwargs: dict,
) -> List[Interaction]:
    """Worker for detailed trajectory parallelism.

    Reloads a Universe per process from ``topology``. When chain IDs were
    assigned, that path is the prepped PDB, not the original structure.
    """
    universe = Universe(topology, trajectory) if trajectory else Universe(topology)
    universe.trajectory[frame_idx]
    return analyzer._contacts_on_current_frame(universe, **frame_kwargs)

