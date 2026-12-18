"""
Main contact analyzer for KINSHIP.

Provides unified interface for contact analysis with both discrete and continuous scoring.
"""
import logging
from contextlib import nullcontext

from typing import Any, Collection, List, Dict, Mapping, Optional, Sequence, Tuple, Union
import warnings
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

from kinship.chemistry.registry import MAIN_CHAIN_PART_ATOMS
from kinship.core.interaction_types import InteractionType
from kinship.contacts.scorers import Scorer, get_scorer
from kinship.contacts.detectors.base import (
    InteractionDetector,
    _RESIDUE_CACHE,
    chemistry_part,
    is_nucleic,
    install_water_names,
    residue_atom_selection,
)
from kinship.core.interaction import Interaction
from kinship.core.contact_result import ContactResult
from kinship.contacts.detectors.salt_bridge import SaltBridgeDetector
from kinship.contacts.detectors.hbond import HydrogenBondDetector
from kinship.contacts.detectors.hydrophobic import HydrophobicDetector
from kinship.contacts.detectors.pi_pi import PiPiDetector
from kinship.contacts.detectors.cation_pi import CationPiDetector
from kinship.contacts.detectors.halogen_bond import HalogenBondDetector
from kinship.contacts.detectors.metal import MetalCoordinationDetector
from kinship.contacts.detectors.vdw import VanDerWaalsDetector
from kinship.contacts.detectors.base_pair import BasePairDetector
from kinship.contacts.detectors.base_stacking import BaseStackingDetector
from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.chemistry.ligand import install_ligand_chemistry, perceive_ligands
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.contacts.fast.parallel import worker_count
from kinship.contacts.fast.result_builder import (
    ContactPresence,
    detailed_type_bits,
    merge_detailed_by_pair,
)
from kinship.core.type_bits import TYPES_CHANNEL
from kinship.contacts.fast.trajectory import _trajectory_filename, analyze_trajectory_fast
from kinship.contacts.trajectory_run import (
    find_density_sites,
    run_directory,
    run_frame_blocks,
    split_frames,
    worker_files,
)
from kinship.contacts.options import AnalysisOptions
from kinship.contacts.selections import (
    LigandSpec,
    check_fast_ligand_numbering,
    ligand_keys,
    ligand_residues,
    macromolecule_selection,
    mark_ligand_endpoints,
    residue_label,
    solute_selection,
    warn_custom_residue_atoms,
    warn_left_out_residues,
)
from kinship.core.constants import (
    DEFAULT_WATER_NAMES,
    MAX_CA_DIST,
    MIN_MEAN_CONTACT_SCORE,
    MIN_SEQ_SEPARATION,
    POLAR_ATOM_NAMES,
    SITE_CUTOFF,
)
from kinship.contacts.hydrogen_utils import require_hydrogens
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
from kinship.water.coordinates import assign_waters_to_sites
from kinship.water.limits import abort_if_too_many_waters, water_molecule_count

logger = logging.getLogger(__name__)


class ContactAnalyzer:
    """
    Unified contact analyzer for protein structures and trajectories.
    
    Supports both discrete (KIN-style) and continuous (KIF-style) scoring.
    Detects salt bridges, hydrogen bonds, metal coordination, halogen bonds,
    cation-pi, pi-pi stacking, hydrophobic, base pairing, base stacking, and
    van der Waals contacts.
    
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
        **scorer_kwargs: Any,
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
            InteractionType.HALOGEN_BOND: HalogenBondDetector,
            InteractionType.METAL: MetalCoordinationDetector,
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
        ligands: Union[Sequence[str], Mapping[str, str], str, None] = None,
        include_waters: bool = False,
        water_mode: str = "individual",
        water_shell_radius: Optional[float] = 8.0,
        water_names: Collection[str] = DEFAULT_WATER_NAMES,
        n_jobs: int = 1,
        water_contacts_only: bool = False,
        active_region: Optional[str] = None,
        active_region_radius: float = 8.0,
        active_region_com: bool = False,
        active_region_only: bool = True,
        site_density_threshold: float = 1.0,
        site_grid_spacing: float = 0.5,
        site_output: Optional[str] = "water_density",
        site_cutoff: float = SITE_CUTOFF,
        water_model: str = "TIP3P",
        scratch_dir: Optional[str] = None,
        min_mean_score: float = MIN_MEAN_CONTACT_SCORE,
        ignore_vdw_in_label: bool = False,
        merge_types: bool = False,
        ca_only: Optional[bool] = None,
    ) -> ContactResult:
        """
        Analyze contacts in a structure or trajectory.

        Protein and nucleic acid are always analyzed. Ligands are analyzed
        only when named in ``ligands``, and waters only with
        ``include_waters``. Ions, cofactors, and other residues are left out,
        with a warning that lists them.

        Args:
            topology: Path to topology/structure file (PDB, GRO, etc.).
            trajectory: Optional path to trajectory file (XTC, DCD, etc.).
            first_res: First protein or nucleic-acid residue to analyze
                  (default: first in structure). Named ligands are analyzed
                  wherever they are numbered.
            last_res: Last protein or nucleic-acid residue to analyze
                  (default: last in structure).
            stride: Analyze every Nth frame (default: 1 = all frames).
            fast: Use fast vectorized analysis for trajectories (default: True).
                  The fast method computes H-bonds once upfront and uses
                  vectorized distance calculations. Much faster for large
                  trajectories but detects fewer interaction types
                  (salt bridge, hbond, hydrophobic, other).
            ligands: Ligands to include. Residue names (``["ATP"]``), a dict
                  from residue name to the label used to compare different
                  ligands across structures (``{"ATP": "LIG"}``), or an
                  MDAnalysis selection string. A single residue name must be
                  a list, since a bare string is read as a selection. Default
                  None analyzes no ligands.
            include_waters: If True, include water–solute and water–water
                  hydrogen bonds. Honored by both the fast and detailed
                  detectors. Default False.
            water_mode: How to handle water atoms:
                  'individual': Each water is a separate atom group.
                  'clustered': Water atoms are grouped into site centroids.
                  Works with fast and detailed (``fast=False``) trajectory
                  analysis; detailed needs no charges.
                  Default 'individual'.
            water_shell_radius: Waters within this many Å of any protein,
                  nucleic-acid, or named-ligand atom, re-evaluated on every
                  frame. Default 8.0. Pass None for every water. Ignored when
                  ``include_waters`` is False or an active region is used.
            water_names: Residue names treated as water.
            n_jobs: Number of processes for trajectory frame scoring
                  (default: 1). Honored by both fast and detailed analysis.
                  Use a value > 1 to parallelize frames, or -1 for all CPUs.
                  Requires on-disk topology and trajectory files.
            water_contacts_only: If True, skip solute–solute pairs (protein–
                  protein, nucleic–nucleic, etc.). Water–water and water–
                  solute contacts (protein, nucleic acid, named ligands)
                  are still detected.
            active_region: MDAnalysis selection (for example
                  ``resname ATP``) whose neighborhood sets which waters are
                  analyzed: only waters within ``active_region_radius`` of it,
                  in place of the water shell. It limits waters only; protein,
                  nucleic-acid, and ligand contacts with each other are
                  analyzed everywhere (drop them with ``water_contacts_only``).
                  A ligand used as the reference must also be named in
                  ``ligands`` for its own contacts to be kept. Trajectory
                  analysis (fast or detailed) with ``include_waters`` only.
            active_region_radius: Sphere radius in Å around that reference.
                  Default 8.0.
            active_region_com: If True, the sphere is centered on the
                  reference center of mass from frame 0, fixed for the run.
            active_region_only: If True and a reference is set, only waters
                  in that sphere are analyzed. Default True.
            site_density_threshold: Minimum bulk-relative density for a
                  local maximum to become a clustered site. 1 is bulk water,
                  the same scale as the DX file. Default 1.0.
            site_grid_spacing: Density grid spacing in Å. Default 0.5.
            site_output: Stem for the clustered-mode density files written
                  in the working directory. Writes ``<stem>.dx`` and hotspot
                  ``<stem>.pdb``. Default ``water_density``. Pass None to
                  skip the files.
            site_cutoff: Distance in Å used to assign waters to clustered
                  sites. Default 1.5.
            water_model: Solvent model used to scale the density map to bulk
                  units (``TIP3P``, ``TIP4P``, ``SPC``, or ``water``). Default
                  ``TIP3P``. A warning is issued when this default is left
                  unchanged.
            scratch_dir: Directory for temporary alignment and hit files.
                  Default is the current working directory.
            min_mean_score: Fast trajectory analysis drops a contact whose
                  mean score over the analyzed frames is below this value
                  (for binary scoring, its occupancy). Default 0.1
                  (``MIN_MEAN_CONTACT_SCORE``). Pass 0.0 to keep every
                  contact scored on at least one frame. Detailed analysis
                  keeps every contact it detects.
            ignore_vdw_in_label: How a contact with several types over the
                  frames is labelled. Each trajectory result has a
                  ``"types"`` score channel: per frame, the bits
                  (``kinship.core.type_bits.TYPE_BITS``) of every type
                  detected, with ``vdw`` only on frames with nothing more
                  specific. A frame counts once, for its top type, and the
                  label is the type that tops the most frames. With True, the
                  label is the most common type other than ``vdw`` whenever
                  the contact has one. Default False. Applies to fast
                  analysis and to detailed analysis with ``merge_types``;
                  ``ContactResult.relabel_types`` changes it afterwards.
            merge_types: Detailed trajectory analysis only. If True, keep one
                  row per residue pair, present on each frame where any
                  interaction between them is detected, labelled as for
                  ``ignore_vdw_in_label``, with the parts of the labelled
                  type's rows, as the fast path does. Default
                  False keeps one row per type and residue part.
            ca_only: Removed. Passing it raises TypeError. Candidate pairs
                  always use CA/C4'/P for protein and nucleic acid and every
                  heavy atom of named ligands and waters.
        Returns:
            ContactResult containing detected interactions and scores.
        Raises:
            ValueError: The structure has no hydrogen atoms. Add hydrogens
                before analysis.
        """
        if ca_only is not None:
            raise TypeError(
                "ca_only was removed. Ligands are analyzed only when named: pass "
                "ligands=['ATP'] to include them. Candidate pairs always use "
                "CA/C4'/P for protein and nucleic acid."
            )
        options = AnalysisOptions(
            first_res=first_res,
            last_res=last_res,
            stride=stride,
            fast=fast,
            ligands=ligands,
            include_waters=include_waters,
            water_mode=water_mode,
            water_shell_radius=water_shell_radius,
            water_names=water_names,
            n_jobs=n_jobs,
            water_contacts_only=water_contacts_only,
            active_region=active_region,
            active_region_radius=active_region_radius,
            active_region_com=active_region_com,
            active_region_only=active_region_only,
            site_density_threshold=site_density_threshold,
            site_grid_spacing=site_grid_spacing,
            site_output=site_output,
            site_cutoff=site_cutoff,
            water_model=water_model,
            scratch_dir=scratch_dir,
            min_mean_score=min_mean_score,
            ignore_vdw_in_label=ignore_vdw_in_label,
            merge_types=merge_types,
        )
        universe = Universe(topology, trajectory) if trajectory else Universe(topology)
        return self._analyze_universe(universe, topology, trajectory, options)

    def _analyze_universe(
        self,
        universe: Universe,
        source_file: str,
        trajectory=None,
        options: Optional[AnalysisOptions] = None,
        **option_values,
    ) -> ContactResult:
        """Analyze an open Universe; ``options`` or ``option_values`` are those of ``analyze``."""
        if options is None:
            options = AnalysisOptions(**option_values)
        elif option_values:
            raise TypeError("Pass options or option values, not both")
        require_hydrogens(universe, source_file)

        prepped_pdb = None
        # Chain IDs may be reassigned below; drop residue selections cached by detectors.
        universe.__dict__.pop(_RESIDUE_CACHE, None)
        if needs_chain_assignment(universe):
            assign_chain_ids(universe)
            # PDB drops charges. Fast trajectory analysis needs them, so write PQR
            # when the original topology (prmtop, psf, …) already had charges.
            write_pqr = (
                options.fast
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
            universe = load_prepped_universe(prepped_pdb, trajectory)

        ligand_spec = LigandSpec.parse(options.ligands)
        named_ligands = ligand_residues(universe, ligand_spec, options.water_names)
        ligand_selection = ligand_spec.clause
        warn_left_out_residues(universe, named_ligands, options.water_names)
        warn_custom_residue_atoms(universe)
        ligand_chemistry = perceive_ligands(named_ligands)
        install_ligand_chemistry(universe, ligand_chemistry)

        all_resids = universe.residues.resids
        options = options.replace(
            first_res=int(all_resids.min()) if options.first_res is None else options.first_res,
            last_res=int(all_resids.max()) if options.last_res is None else options.last_res,
        )

        n_frames = len(universe.trajectory)
        contains_nucleic_acid = any(
            DEFAULT_CHEMISTRY.kind_for(name) == MoleculeKind.NUCLEIC_ACID
            for name in universe.residues.resnames
        )
        if n_frames > 1 and options.fast and contains_nucleic_acid:
            warnings.warn(
                "Fast nucleic-acid chemistry is not yet implemented; using detailed detectors.",
                UserWarning,
            )
            options = options.replace(fast=False)

        if n_frames == 1:
            mode = "single-frame"
        elif not options.fast:
            mode = "detailed"
        else:
            mode = "clustered" if options.water_mode == "clustered" else "individual"
        options.warn_unused(mode)

        if n_frames == 1:
            result = self._analyze_single_frame(universe, source_file, options, ligand_selection)
        elif options.fast:
            if not hasattr(universe.atoms, 'charges'):
                raise ValueError("Fast trajectory analysis requires a universe with charge information. Either use a topology "
                "file with charges (prmtop, tpr, pqr, psf, parm7, mol2) or use fast=False to use the detailed contact analysis.")
            check_fast_ligand_numbering(universe, named_ligands)
            result = analyze_trajectory_fast(
                self,
                universe,
                source_file,
                options,
                topology=prepped_pdb or source_file,
                trajectory=trajectory,
                ligand_selection=ligand_selection,
                ligand_chemistry=ligand_chemistry,
            )
        else:
            result = self._analyze_trajectory(
                universe,
                source_file,
                options,
                topology=prepped_pdb or source_file,
                trajectory=trajectory,
                ligand_selection=ligand_selection,
                ligand_chemistry=ligand_chemistry,
            )
        result = mark_ligand_endpoints(result, ligand_keys(named_ligands), ligand_spec.labels)
        if prepped_pdb:
            result.metadata["prepped_pdb"] = prepped_pdb
        result.metadata["ligands"] = [residue_label(residue) for residue in named_ligands]
        if ligand_spec.labels:
            result.metadata["ligand_labels"] = dict(ligand_spec.labels)
        return result

    def _analyze_single_frame(
        self,
        universe: Universe,
        source_file: str,
        options: AnalysisOptions,
        ligand_selection: Optional[str] = None,
    ) -> ContactResult:
        """Analyze a single frame/structure."""
        all_interactions = self._contacts_on_current_frame(
            universe,
            options.first_res,
            options.last_res,
            options.water_names,
            ligand_selection,
            water_selection=options.water_heavy_selection(universe, ligand_selection, use_region=False),
            water_contacts_only=options.water_contacts_only,
        )
        logger.debug(f"Num interactions {len(all_interactions)}")
        self._annotate_interaction_endpoints(all_interactions, universe, options.water_names)
        return ContactResult(
            interactions=all_interactions,
            scores=None,
            scoring_type=self.scorer.name,
            source_file=source_file,
            metadata={
                "first_res": options.first_res,
                "last_res": options.last_res,
            },
        )

    def _analyze_trajectory(
        self,
        universe: Universe,
        source_file: str,
        options: AnalysisOptions,
        *,
        topology: Optional[str] = None,
        trajectory=None,
        ligand_selection: Optional[str] = None,
        ligand_chemistry=None,
    ) -> ContactResult:
        """Analyze multiple frames in a trajectory (slow, detailed method).

        Waters follow the fast path: an active region limits them, and
        ``water_mode="clustered"`` replaces them with density-grid sites
        (``WCL``) found on the aligned trajectory. A water outside every site
        is left out, and contacts are scored on the aligned frames so they
        sit with the site centers.
        """
        n_frames = len(universe.trajectory)
        if self.scorer.name != "binary":
            warnings.warn(
                f"Detailed trajectory analysis scores each contact as present (1) or "
                f"absent (0); {self.scorer.name} scoring needs fast=True.",
                UserWarning,
                stacklevel=3,
            )

        region_waters, _ = options.region_selections(universe, ligand_selection)
        topology = topology or source_file
        site_centers: Dict[int, np.ndarray] = {}
        score_universe = universe
        frame_indices = list(range(0, n_frames, options.stride))
        # Only clustered mode writes files: the aligned trajectory.
        with run_directory(options) if options.clustered else nullcontext() as run_dir:
            if options.clustered:
                sites = find_density_sites(universe, options, run_dir, topology, region_waters)
                site_centers = sites.centers
                if sites.aligned_trajectory:
                    trajectory = sites.aligned_trajectory
                    score_universe = Universe(topology, trajectory)
                    install_ligand_chemistry(score_universe, ligand_chemistry or {})
                    # The aligned trajectory holds only the strided frames.
                    frame_indices = list(range(len(frame_indices)))

            frame_kwargs = dict(
                ligand_chemistry=ligand_chemistry,
                first_res=options.first_res,
                last_res=options.last_res,
                water_names=options.water_names,
                ligand_selection=ligand_selection,
                water_selection=options.water_heavy_selection(universe, ligand_selection),
                water_contacts_only=options.water_contacts_only,
                site_centers=site_centers if options.clustered else None,
                site_cutoff=options.site_cutoff,
            )
            files = worker_files(
                score_universe,
                topology,
                _trajectory_filename(score_universe, trajectory),
                options.n_jobs,
                len(frame_indices),
            )
            if files:
                logger.info(
                    "Detailed trajectory analysis using %s process(es) over %s frames",
                    options.n_jobs,
                    len(frame_indices),
                )
                # Four blocks per worker keep the workers busy when frames differ in cost.
                n_blocks = 4 * worker_count(options.n_jobs, len(frame_indices))
            else:
                n_blocks = 1
            presence = ContactPresence()
            for block in run_frame_blocks(
                score_universe,
                files,
                split_frames(frame_indices, n_blocks),
                options.n_jobs,
                _detect_frame_block,
                self,
                frame_kwargs,
                stage="Detecting contacts",
            ):
                presence.update(block)
            interactions = presence.interactions()
            scores = presence.scores(len(frame_indices))
            self._annotate_interaction_endpoints(interactions, score_universe, options.water_names)
            if options.merge_types:
                interactions, scores, type_bits = merge_detailed_by_pair(
                    interactions, scores, options.ignore_vdw_in_label
                )
            else:
                type_bits = detailed_type_bits(interactions, scores)

        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="binary",  # 1 on each frame the contact is detected
            source_file=source_file,
            score_channels={TYPES_CHANNEL: type_bits},
            metadata={
                "merge_types": options.merge_types,
                "ignore_vdw_in_label": options.ignore_vdw_in_label if options.merge_types else False,
                "first_res": options.first_res,
                "last_res": options.last_res,
                "n_frames": n_frames,
                "stride": options.stride,
                "frames_analyzed": len(frame_indices),
                "n_jobs": options.n_jobs,
                "method": "detailed",
                "water_mode": options.water_mode if options.include_waters else None,
                "water_sites": (
                    {str(site_id): center.tolist() for site_id, center in site_centers.items()}
                    if options.clustered
                    else {}
                ),
            },
        )

    def _contacts_on_current_frame(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        water_names,
        ligand_selection: Optional[str],
        water_selection: Optional[str] = None,
        water_contacts_only: bool = False,
    ) -> List[Interaction]:
        """Detect contacts in the universe's current frame.

        ``water_selection`` is the heavy atoms of the analyzed waters (the
        water shell or an active region); None leaves waters out. Water
        contacts use the H-bond detector when the waters have hydrogens, and
        a heavy-atom distance search when they do not. ``water_contacts_only``
        drops solute contacts without changing how water contacts are found.
        """
        install_water_names(universe, water_names or DEFAULT_WATER_NAMES)
        water_hits = []
        if water_selection and not _waters_have_hydrogens(universe, water_names):
            water_hits = self._detect_all_water_contacts(universe, water_selection, ligand_selection)
            if water_contacts_only:
                return water_hits
            water_selection = None  # solute contacts below; waters are done
        include_waters = bool(water_selection)
        candidates = self._candidate_atoms(
            universe, first_res, last_res, ligand_selection, water_selection
        )
        residue_pairs = self._get_candidate_pairs(
            universe, candidates, water_names, include_waters,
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
        return frame_interactions + water_hits

    def _detect_all_water_contacts(
        self,
        universe: Universe,
        water_selection: str,
        ligand_selection: Optional[str] = None,
        cutoff: float = 3.5,
    ) -> List[Interaction]:
        """Find water H-bonds with one neighbor search (X-ray friendly, no hydrogens).

        Waters within reach of a named ligand's metal atom are also checked
        with the metal coordination detector.
        """
        from scipy.spatial import cKDTree

        waters = universe.select_atoms(f"({water_selection}) and name O*")
        if len(waters) == 0:
            return []

        abort_if_too_many_waters(water_molecule_count(waters))

        solute = universe.select_atoms(
            f"{solute_selection(ligand_selection)} and (name {' '.join(POLAR_ATOM_NAMES)}) "
            "and not name H*"
        )
        interactions = []
        seen = set()

        def _chain(atom) -> str:
            return str(getattr(atom, "chainID", "") or "")

        def _part(atom) -> str:
            chemistry = DEFAULT_CHEMISTRY.get(atom.resname)
            if is_nucleic(chemistry):
                return chemistry_part(chemistry, atom.name)
            return "mc" if atom.name in MAIN_CHAIN_PART_ATOMS else "sc"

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
        return interactions + self._metal_water_contacts(universe, waters, ligand_selection)

    def _metal_water_contacts(self, universe, water_oxygens, ligand_selection) -> List[Interaction]:
        """Coordination of named-ligand metals by the given water oxygens."""
        from scipy.spatial import cKDTree

        from kinship.chemistry.ligand import ligand_chemistry

        detector = self.detectors.get(InteractionType.METAL)
        if detector is None or not ligand_selection or len(water_oxygens) == 0:
            return []
        metals = [
            atom
            for atom in universe.select_atoms(f"({ligand_selection}) and not name H*")
            if atom.name in getattr(
                ligand_chemistry(universe, atom.resid, str(getattr(atom, "chainID", "") or "")),
                "metal_atoms",
                (),
            )
        ]
        if not metals:
            return []
        tree = cKDTree(water_oxygens.positions)
        pairs = set()
        for metal in metals:
            for index in tree.query_ball_point(metal.position, detector.cutoff):
                water = water_oxygens[index]
                pairs.add((
                    int(metal.resid), str(getattr(metal, "chainID", "") or ""),
                    int(water.resid), str(getattr(water, "chainID", "") or ""),
                ))
        interactions = []
        for metal_resid, metal_chain, water_resid, water_chain in sorted(pairs):
            found = detector.detect(metal_resid, water_resid, universe, metal_chain, water_chain)
            interactions.extend(found or [])
        return interactions

    @staticmethod
    def _candidate_atoms(
        universe: Universe,
        first_res: int,
        last_res: int,
        ligand_selection: Optional[str] = None,
        water_selection: Optional[str] = None,
    ):
        """Atoms whose distances choose candidate residue pairs.

        CA, backbone O, C4', or P for each protein or nucleic-acid residue in
        ``first_res``–``last_res``, every heavy atom of the named ligands, and
        the water heavy atoms in ``water_selection``.
        Distances ignore periodic images, so the backbone O keeps sequence
        neighbors paired when a molecule is split across the box on some frames.
        """
        groups = [
            f"({macromolecule_selection()} and name CA O C4' C4* P "
            f"and resid {int(first_res)}:{int(last_res)})"
        ]
        if ligand_selection:
            groups.append(f"({ligand_selection} and not name H*)")
        if water_selection:
            groups.append(f"({water_selection})")
        return universe.select_atoms(" or ".join(groups))

    def _get_candidate_pairs(
        self,
        universe: Universe,
        ag_atoms,
        water_names: dict,
        include_waters: bool = False,
        water_contacts_only: bool = False,
    ) -> List[Tuple[int, str, int, str, str]]:
        """Get candidate residue pairs based on representative-atom distance."""
        water_names = set(water_names or DEFAULT_WATER_NAMES)
        if len(ag_atoms) == 0:
            return []
        if include_waters:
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
            InteractionType.METAL,
            InteractionType.HALOGEN_BOND,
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
        """Hydrogen bonds and metal coordination of a pair with a water."""
        interactions = []
        for int_type in (InteractionType.HBOND, InteractionType.METAL):
            detector = self.detectors.get(int_type)
            if detector is None:
                continue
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

        water_names = set(water_names or DEFAULT_WATER_NAMES)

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


def _detect_frame_block(
    universe: Universe,
    frame_indices: List[int],
    first_position: int,
    analyzer: "ContactAnalyzer",
    frame_kwargs: dict,
) -> ContactPresence:
    """Detailed contacts on one block of frames, as the frames each contact is present on.

    Runs in this process or in a worker, whose Universe opens ``topology``
    (the prepped PDB when chain IDs were assigned) without ligand roles.
    """
    frame_kwargs = dict(frame_kwargs)
    chemistry = frame_kwargs.pop("ligand_chemistry", None)
    site_centers = frame_kwargs.pop("site_centers", None)
    site_cutoff = frame_kwargs.pop("site_cutoff", SITE_CUTOFF)
    if chemistry is not None:
        install_ligand_chemistry(universe, chemistry)
    presence = ContactPresence()
    for position, frame in enumerate(frame_indices, start=first_position):
        universe.trajectory[frame]
        interactions = analyzer._contacts_on_current_frame(universe, **frame_kwargs)
        if site_centers is not None and frame_kwargs.get("water_selection"):
            interactions = _waters_to_sites(
                interactions, universe, frame_kwargs.get("water_names"), site_centers, site_cutoff
            )
        presence.add(position, interactions)
    return presence


def _waters_to_sites(interactions, universe, water_names, site_centers, cutoff):
    """Replace this frame's waters with the density site each one sits in.

    A water is in the nearest site within ``cutoff`` of its oxygen. Contacts
    of a water outside every site are left out, and so are two waters in one
    site, as in fast clustered analysis.
    """
    from dataclasses import replace

    names = set(water_names or DEFAULT_WATER_NAMES)

    def water_key(resid, chain):
        # Residue numbers repeat in large boxes (a .gro wraps at 99999); chains tell them apart.
        return int(resid), str(chain or "")

    water_keys = {
        water_key(endpoint.number, endpoint.chain)
        for interaction in interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name in names
    }
    if not water_keys:
        return list(interactions)
    oxygens = universe.select_atoms(f"resname {' '.join(sorted(names))} and name O*")
    oxygens = oxygens[np.isin(oxygens.resids, sorted({resid for resid, _ in water_keys}))]
    chains = [getattr(atom, "chainID", "") for atom in oxygens]
    keep = [water_key(resid, chain) in water_keys for resid, chain in zip(oxygens.resids, chains)]
    oxygens = oxygens[np.asarray(keep, dtype=bool)]
    assignments, _, _ = assign_waters_to_sites(oxygens.positions, site_centers, cutoff)
    site_of = {
        water_key(atom.resid, getattr(atom, "chainID", "")): int(site_id)
        for atom, site_id in zip(oxygens, assignments)
        if site_id != -1
    }

    def site_endpoint(site_id):
        return Endpoint.from_residue(
            "WCL",
            site_id,
            water_info={"site_id": site_id, "center": np.asarray(site_centers[site_id]).tolist()},
        )

    by_key = {}
    for interaction in interactions:
        endpoints = []
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            if endpoint.name not in names:
                endpoints.append(endpoint)
                continue
            site_id = site_of.get(water_key(endpoint.number, endpoint.chain))
            if site_id is None:
                break
            endpoints.append(site_endpoint(site_id))
        if len(endpoints) < 2:
            continue
        first, second = endpoints
        if first.name == "WCL" and second.name == "WCL" and first.number == second.number:
            continue
        mapped = replace(interaction, endpoint1=first, endpoint2=second)
        by_key.setdefault(mapped.key, mapped)
    return list(by_key.values())


def _waters_have_hydrogens(universe: Universe, water_names) -> bool:
    """True when the topology has water hydrogens (absent from most crystal structures)."""
    names = " ".join(sorted(set(water_names or DEFAULT_WATER_NAMES)))
    return len(universe.select_atoms(f"resname {names} and name H*")) > 0
