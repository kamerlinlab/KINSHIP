"""
Main contact analyzer for KINSHIP.

Provides unified interface for contact analysis with both discrete and continuous scoring.
"""
import logging

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple, Union, TYPE_CHECKING
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis as HBA

from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from kinship.contacts import serialization

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.scorers import Scorer, BinaryScorer, SigmoidScorer, get_scorer
from kinship.contacts.detectors.base import DetectedInteraction, InteractionDetector
from kinship.contacts.detectors.salt_bridge import SaltBridgeDetector
from kinship.contacts.detectors.hbond import HydrogenBondDetector
from kinship.contacts.detectors.hydrophobic import HydrophobicDetector
from kinship.contacts.detectors.pi_pi import PiPiDetector
from kinship.contacts.detectors.cation_pi import CationPiDetector
from kinship.contacts.detectors.vdw import VanDerWaalsDetector
from kinship.watcon import watcon_clustering

logger = logging.getLogger(__name__)

# Pre-filtering constants
MAX_CA_DIST = 20.0  # Maximum CA-CA distance to consider
MIN_SEQ_SEPARATION = 3  # Minimum sequence separation between residues
MAX_HEAVY_DIST = 6.0  # Max heavy atom distance for contact scoring

# Amino acid definitions for interaction type classification
POSITIVE_SB_RESIDUES = ("LYS", "ARG", "HIP")
NEGATIVE_SB_RESIDUES = ("GLU", "ASP", "CYM")
HYDROPHOBIC_RESIDUES = ("ALA", "VAL", "LEU", "ILE", "PRO", "PHE", "CYS", "CYM", "MET", "TRP")
POLAR_RESIDUES  = ("SER", "THR", "ASN", "GLN", "CYS", "HIS", "HIE", "HID") #Leave room for custom residues?
# Aromatic residues for pi-pi and cation-pi detection
AROMATIC_RESIDUES = ("TYR", "PHE", "TRP", "HIS", "HIE", "HID", "HSD", "HSE", "HSP")
CATIONIC_RESIDUES = ("LYS", "ARG")

DEFAULT_WATER_NAMES = {"WAT", "HOH", "TIP3", "TIP4", "TIP5", "SOL", "H2O"}
@dataclass
class ContactResult:
    """
    Container for contact analysis results.
    
    Supports both single-frame and multi-frame analyses, with either
    discrete (binary) or continuous (sigmoid) scoring.
    
    Attributes:
        interactions: List of detected interactions.
        scores: DataFrame with contact scores (frames x interactions).
        scoring_type: Type of scoring used ('binary' or 'sigmoid').
        source_file: Path to the analyzed structure/trajectory.
        metadata: Additional analysis metadata.
    """
    
    interactions: List[DetectedInteraction] = field(default_factory=list)
    scores: Optional[pd.DataFrame] = None
    scoring_type: str = "binary"
    source_file: str = ""
    metadata: Dict = field(default_factory=dict)
    
    @property
    def n_interactions(self) -> int:
        """Number of detected interactions."""
        return len(self.interactions)
    
    @property
    def n_frames(self) -> int:
        """Number of frames analyzed."""
        if self.scores is None:
            return 1
        return len(self.scores)
    
    def get_occupancies(self) -> Dict[str, float]:
        """
        Calculate occupancy (fraction of frames) for each interaction.
        
        For binary scoring: fraction of frames where interaction is present.
        For sigmoid scoring: fraction of frames where score > 0.
        For continuous scoring: returns mean score values.
        
        Returns:
            Dictionary mapping interaction labels to occupancies/scores.
        """
        if self.scores is None:
            return {i.to_string(): 1.0 for i in self.interactions}
        
        occupancies = {}
        for col in self.scores.columns:

            if self.scoring_type == "continuous":
                # For KIF continuous scores, return the mean score directly
                occupancies[col] = float(self.scores[col].mean())
            elif self.scoring_type == "binary":
                occupancies[col] = (self.scores[col] > 0).mean()
            else:
                # sigmoid or other scoring types
                occupancies[col] = (self.scores[col] > 0).mean()
        return occupancies
    
    def get_scores_for_contact(
        self,
        res1_num: Optional[int] = None,
        res2_num: Optional[int] = None,
        res1_name: Optional[str] = None,
        res2_name: Optional[str] = None,
        interaction_type: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """
        Get per-frame scores for a specific contact.
        
        Search for a contact by residue numbers and/or names. Returns the
        scores across all frames for that contact.
        
        Args:
            res1_num: Residue number of first residue.
            res2_num: Residue number of second residue.
            res1_name: Three-letter name of first residue (e.g., 'TRP').
            res2_name: Three-letter name of second residue (e.g., 'ARG').
            interaction_type: Type of interaction (e.g., 'hbond', 'hydrophobic').
        
        Returns:
            pandas Series with scores per frame, or None if contact not found.
            
        Examples:
            >>> result = load_kif("contacts.csv")
            >>> # Get scores by residue numbers
            >>> scores = result.get_scores_for_contact(res1_num=3, res2_num=6)
            >>> # Get scores by residue names and numbers
            >>> scores = result.get_scores_for_contact(res1_name='TRP', res1_num=3,
            ...                                        res2_name='ARG', res2_num=6)
            >>> # With interaction type filter
            >>> scores = result.get_scores_for_contact(res1_num=3, res2_num=6,
            ...                                        interaction_type='hbond')
        """
        if self.scores is None or self.scores.empty:
            return None
        
        for idx, interaction in enumerate(self.interactions):
            # Check residue numbers
            if res1_num is not None and interaction.res1_num != res1_num:
                continue
            if res2_num is not None and interaction.res2_num != res2_num:
                continue
            
            # Check residue names (case-insensitive)
            if res1_name is not None and interaction.res1_name.upper() != res1_name.upper():
                continue
            if res2_name is not None and interaction.res2_name.upper() != res2_name.upper():
                continue
            
            # Check interaction type
            if interaction_type is not None:
                if interaction.interaction_type.to_string().lower() != interaction_type.lower():
                    continue
            
            # Found matching contact - return scores
            if idx < len(self.scores.columns):
                return self.scores.iloc[:, idx]
        
        # Try reverse order (res2 <-> res1)
        for idx, interaction in enumerate(self.interactions):
            if res1_num is not None and interaction.res2_num != res1_num:
                continue
            if res2_num is not None and interaction.res1_num != res2_num:
                continue
            if res1_name is not None and interaction.res2_name.upper() != res1_name.upper():
                continue
            if res2_name is not None and interaction.res1_name.upper() != res2_name.upper():
                continue
            if interaction_type is not None:
                if interaction.interaction_type.to_string().lower() != interaction_type.lower():
                    continue
            
            if idx < len(self.scores.columns):
                return self.scores.iloc[:, idx]
        
        return None
    
    def filter_by_occupancy(self, min_occupancy: float = 0.5) -> "ContactResult":
        """Filter interactions by minimum occupancy."""
        occupancies = self.get_occupancies()
        filtered_interactions = [
            i for i in self.interactions
            if occupancies.get(i.to_string(), 0) >= min_occupancy
        ]
        filtered_scores = None
        if self.scores is not None:
            cols_to_keep = [
                col for col in self.scores.columns
                if occupancies.get(col, 0) >= min_occupancy
            ]
            filtered_scores = self.scores[cols_to_keep]
        
        return ContactResult(
            interactions=filtered_interactions,
            scores=filtered_scores,
            scoring_type=self.scoring_type,
            source_file=self.source_file,
            metadata=self.metadata,
        )
    
    def filter_by_type(
        self, 
        interaction_types: List[InteractionType]
    ) -> "ContactResult":
        """Filter interactions by type."""
        filtered_interactions = [
            i for i in self.interactions
            if i.interaction_type in interaction_types
        ]
        filtered_labels = {i.to_string() for i in filtered_interactions}
        
        filtered_scores = None
        if self.scores is not None:
            cols_to_keep = [
                col for col in self.scores.columns
                if col in filtered_labels
            ]
            filtered_scores = self.scores[cols_to_keep]

        return ContactResult(
            interactions=filtered_interactions,
            scores=filtered_scores,
            scoring_type=self.scoring_type,
            source_file=self.source_file,
            metadata=self.metadata,
        )
    
    def merge(
        self,
        other: "ContactResult",
        name: str = "merged",
    ) -> "ContactResult":
        """
        Merge two ContactResults into one.
        
        This is useful for combining protein-protein and protein-ligand contacts
        to create a unified contact network for KIN/KIF analysis.
        
        Args:
            other: Another ContactResult to merge with this one.
            name: Name for the merged result.
            
        Returns:
            New ContactResult containing interactions from both inputs.
            
        Example:
            >>> # Analyze protein-protein contacts
            >>> pp_result = analyzer.analyze("complex.pdb")
            >>> # Analyze protein-ligand contacts
            >>> pl_result = ligand_analyzer.analyze("complex.pdb", "LIG").to_contact_result()
            >>> # Merge for unified analysis
            >>> merged = pp_result.merge(pl_result)
            >>> # Now use in KIN/KIF analysis
            >>> classifier = ClassificationAnalyzer({"bound": merged, "apo": apo_result})
        """
        # Merge interactions
        merged_interactions = list(self.interactions) + list(other.interactions)
        
        # Merge scores DataFrames if both have them
        merged_scores = None
        if self.scores is not None and other.scores is not None:
            # Check if same number of frames
            if len(self.scores) == len(other.scores):
                merged_scores = pd.concat([self.scores, other.scores], axis=1)
            else:
                warnings.warn(
                    f"Cannot merge scores: different number of frames "
                    f"({len(self.scores)} vs {len(other.scores)}). "
                    "Scores will be None in merged result."
                )
        elif self.scores is not None:
            merged_scores = self.scores.copy()
        elif other.scores is not None:
            merged_scores = other.scores.copy()
        
        # Merge metadata
        merged_metadata = {
            'merged_from': [
                self.metadata.get('source', self.source_file),
                other.metadata.get('source', other.source_file),
            ],
            'n_interactions_source1': self.n_interactions,
            'n_interactions_source2': other.n_interactions,
            **self.metadata,
        }
        
        return ContactResult(
            interactions=merged_interactions,
            scores=merged_scores,
            scoring_type=self.scoring_type,
            source_file=name,
            metadata=merged_metadata,
        )
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert interactions to a summary DataFrame.
        
        Returns DataFrame with columns:
            - contact_id: Unique contact identifier (format: RES1NUM-RES2NUM_type)
            - res1_name, res1_num, res2_name, res2_num: Residue info
            - interaction_type: Type of interaction (hbond, hydrophobic, etc.)
            - res1_part, res2_part: Residue parts involved (mc/sc)
            - distance: Contact distance
            - occupancy: For binary scoring - fraction of frames present
                        For continuous scoring - mean score value
        """
        data = []
        occupancies = self.get_occupancies()

        for idx, interaction in enumerate(self.interactions):
            # Create consistent contact_id for comparison
            contact_id = (
                f"{interaction.res1_name}{interaction.res1_num}-"
                f"{interaction.res2_name}{interaction.res2_num}_"
                f"{interaction.interaction_type.to_string()}"
            )
            
            # Try multiple key formats for occupancy lookup
            # Format 1: interaction.to_string() (standard format)
            # Format 2: DataFrame column format (used by legacy loaders)
            occ_key = interaction.to_string()
            occ = occupancies.get(occ_key)
            if occ is None and self.scores is not None and idx < len(self.scores.columns):
                # Fall back to column-name based lookup
                col_key = self.scores.columns[idx]
                occ = occupancies.get(col_key, 1.0)
            elif occ is None:
                occ = 1.0
            
            data.append({
                "contact_id": contact_id,
                "res1_name": interaction.res1_name,
                "res1_num": interaction.res1_num,
                "res2_name": interaction.res2_name,
                "res2_num": interaction.res2_num,
                "interaction_type": interaction.interaction_type.to_string(),
                "res1_part": interaction.res1_part,
                "res2_part": interaction.res2_part,
                "distance": interaction.distance,
                "occupancy": occ,
            })
        
        return pd.DataFrame(data)
    
    def to_network(self, name: Optional[str] = None) -> "InteractionNetwork":
        """
        Convert ContactResult to an InteractionNetwork for further analysis.
        
        Creates an InteractionNetwork object that can be used for:
        - Graph-based analysis (shortest paths, centrality, etc.)
        - Network comparison across structures
        - Community detection
        - Visualization
        
        Args:
            name: Optional name for the network. Defaults to source file basename.
            
        Returns:
            InteractionNetwork populated with the detected interactions.
            
        Example:
            >>> result = analyzer.analyze("protein.pdb")
            >>> network = result.to_network()
            >>> print(f"Residues: {len(network.get_residues())}")
            >>> print(f"Interactions: {len(network)}")
        """
        from kinship.core.interaction_network import InteractionNetwork, Interaction
        
        if name is None:
            name = Path(self.source_file).stem if self.source_file else "ContactNetwork"
        
        network = InteractionNetwork(name=name)
        occupancies = self.get_occupancies()
        
        for interaction in self.interactions:
            # Create residue identifiers in network format
            chain1 = getattr(interaction, 'chain1', 'A') or 'A'
            chain2 = getattr(interaction, 'chain2', 'A') or 'A'
            
            res1_id = f"{interaction.res1_name}-{interaction.res1_num}-{chain1}"
            res2_id = f"{interaction.res2_name}-{interaction.res2_num}-{chain2}"
            
            net_interaction = Interaction(
                residue1=res1_id,
                residue2=res2_id,
                interaction_type=interaction.interaction_type.to_string(),
                distance=interaction.distance,
                frequency=occupancies.get(interaction.to_string(), 1.0),
                metadata={
                    'res1_part': interaction.res1_part,
                    'res2_part': interaction.res2_part,
                }
            )
            network.add_interaction(net_interaction)
        
        network.metadata['source_file'] = self.source_file
        network.metadata['scoring_type'] = self.scoring_type
        network.metadata['n_frames'] = self.n_frames
        
        return network
    
    def to_watcon_network(self, name: Optional[str] = None) -> "WatConNetwork":
        """
        Convert ContactResult to an WatConNetwork for further analysis.
        
        Creates an WatConnNetwork object that can be used for:
        - Graph-based analysis (shortest paths, centrality, etc.)
        - Network comparison across structures
        - Community detection
        - Visualization
        
        Args:
            name: Optional name for the network. Defaults to source file basename.
            
        Returns:
            WatConNetwork populated with the detected interactions.
        
        NOTE: Right now this is exactly the same as to_network, but pointing to the WatConNetwork class specfically

        Example:
            >>> result = analyzer.analyze("protein.pdb")
            >>> network = result.to_watcon_network()
            >>> print(f"Residues: {len(network.get_residues())}")
            >>> print(f"Interactions: {len(network)}")
        """
        from kinship.watcon.watcon_network import WatConNetwork
        from kinship.core.interaction_network import Interaction

        if name is None:
            name = Path(self.source_file).stem if self.source_file else "ContactNetwork"
        
        network = WatConNetwork(name=name)
        occupancies = self.get_occupancies()
        
        for interaction in self.interactions:
            # Create residue identifiers in network format
            chain1 = getattr(interaction, 'chain1', 'A') or 'A'
            chain2 = getattr(interaction, 'chain2', 'A') or 'A'
            
            res1_id = f"{interaction.res1_name}-{interaction.res1_num}-{chain1}"
            res2_id = f"{interaction.res2_name}-{interaction.res2_num}-{chain2}"
            
            net_interaction = Interaction(
                residue1=res1_id,
                residue2=res2_id,
                interaction_type=interaction.interaction_type.to_string(),
                distance=interaction.distance,
                frequency=occupancies.get(interaction.to_string(), 1.0),
                metadata={
                    'res1_part': interaction.res1_part,
                    'res2_part': interaction.res2_part,
                }
            )
            network.add_interaction(net_interaction)
        
        network.metadata['source_file'] = self.source_file
        network.metadata['scoring_type'] = self.scoring_type
        network.metadata['n_frames'] = self.n_frames
        
        return network
    
    def to_kif_network(
        self, 
        target_values: Optional[np.ndarray] = None,
        name: Optional[str] = None,
    ) -> "KIFNetwork":
        """
        Convert ContactResult to a KIFNetwork for conformational analysis.
        
        KIFNetwork allows analysis of how interactions correlate with
        conformational changes (e.g., RMSD, distances, angles).
        
        Args:
            target_values: Optional array of target values (one per frame).
                          If not provided, must be set later on the network.
            name: Optional name for the network.
            
        Returns:
            KIFNetwork populated with frame-by-frame interaction data.
            
        Example:
            >>> result = analyzer.analyze_trajectory("prot.pdb", "traj.dcd")
            >>> rmsd_values = calculate_rmsd(...)  # From your analysis
            >>> kif_network = result.to_kif_network(target_values=rmsd_values)
            >>> importance = kif_network.calculate_importance_scores()
        """
        from kinship.kif.kif_network import KIFNetwork
        from kinship.core.interaction_network import Interaction
        
        if name is None:
            name = Path(self.source_file).stem if self.source_file else "KIFNetwork"
        
        kif = KIFNetwork(name=name)
        
        if self.scores is not None and len(self.scores) > 1:
            # Multi-frame trajectory - add per-frame interactions
            # Use column index to match interactions with scores
            n_cols = len(self.scores.columns)
            n_interactions = len(self.interactions)
            
            for frame_idx in range(len(self.scores)):
                frame_interactions = []
                
                # Match by index (interactions and columns should align)
                for idx, interaction in enumerate(self.interactions):
                    if idx < n_cols:
                        score = self.scores.iloc[frame_idx, idx]
                    else:
                        continue
                        
                    # Only add if interaction is present in this frame
                    if score > 0:
                        chain1 = getattr(interaction, 'chain1', 'A') or 'A'
                        chain2 = getattr(interaction, 'chain2', 'A') or 'A'
                        
                        net_interaction = Interaction(
                            residue1=f"{interaction.res1_name}-{interaction.res1_num}-{chain1}",
                            residue2=f"{interaction.res2_name}-{interaction.res2_num}-{chain2}",
                            interaction_type=interaction.interaction_type.to_string(),
                            distance=interaction.distance,
                            frequency=1.0,  # Present in this frame
                            metadata={
                                'score': float(score),
                                'res1_part': interaction.res1_part,
                                'res2_part': interaction.res2_part,
                            }
                        )
                        frame_interactions.append(net_interaction)
                
                # Add frame with target value if available
                target = target_values[frame_idx] if target_values is not None else 0.0
                kif.add_frame_interactions(frame_interactions, target)
        else:
            # Single frame
            occupancies = self.get_occupancies()
            for interaction in self.interactions:
                chain1 = getattr(interaction, 'chain1', 'A') or 'A'
                chain2 = getattr(interaction, 'chain2', 'A') or 'A'
                
                net_interaction = Interaction(
                    residue1=f"{interaction.res1_name}-{interaction.res1_num}-{chain1}",
                    residue2=f"{interaction.res2_name}-{interaction.res2_num}-{chain2}",
                    interaction_type=interaction.interaction_type.to_string(),
                    distance=interaction.distance,
                    frequency=occupancies.get(interaction.to_string(), 1.0),
                )
                kif.add_interaction(net_interaction)
        
        if target_values is not None:
            kif.target_values = np.array(target_values)
            
        kif.metadata['source_file'] = self.source_file
        kif.metadata['scoring_type'] = self.scoring_type
        
        return kif

    def save(
        self,
        filepath: Union[str, Path],
        format: Optional[str] = None,
    ) -> None:
        """
        Save contact result to file for later loading.
        
        Useful for HPC workflows where trajectory analysis can be submitted
        as a job and results loaded later.
        
        Supported formats (auto-detected from extension):
            - .json: Human-readable JSON format
            - .pkl / .pickle: Python pickle format (fastest)
            - .h5 / .hdf5: HDF5 format (best for large trajectories)
        
        Args:
            filepath: Path to output file.
            format: Format to use. If None, auto-detect from extension.
        
        Example:
            >>> result = analyzer.analyze_trajectory("protein.pdb", "traj.dcd")
            >>> result.save("contacts.h5")  # Save for later
        """
        from kinship.contacts import serialization
        serialization.save(self, filepath, format)
    
    @classmethod
    def load(cls, filepath: Union[str, Path], format: Optional[str] = None) -> "ContactResult":
        """
        Load contact result from file.
        
        Args:
            filepath: Path to saved result file.
            format: Format to use. If None, auto-detect from extension.
        
        Returns:
            Loaded ContactResult object.
        
        Example:
            >>> result = ContactResult.load("contacts.h5")
            >>> print(result.n_interactions)
        """
        from kinship.contacts import serialization
        return serialization.load(filepath, format)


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
            InteractionType.VDW: VanDerWaalsDetector,
        }
        
        for int_type in self.interaction_types:
            if int_type in detector_classes:
                self.detectors[int_type] = detector_classes[int_type]()
    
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
            
        Returns:
            ContactResult containing detected interactions and scores.
        """
        # Load structure/trajectory
        if trajectory:
            universe = Universe(topology, trajectory)
        else:
            universe = Universe(topology)

        if water_mode not in ['clustered', 'individual']:
            raise ValueError("water_mode selection is invalid. Valid options are 'clustered' or 'individual'.")
        
        # Determine residue range
        all_resids = universe.residues.resids
        if first_res is None:
            first_res = int(all_resids.min())
        if last_res is None:
            last_res = int(all_resids.max())
        
        # Analyze frames
        n_frames = len(universe.trajectory)
        
        if n_frames == 1:
            # Single frame analysis
            return self._analyze_single_frame(
                universe, first_res, last_res, topology, water_names, ca_only
            )
        else:
            # Multi-frame analysis
            if fast:
                return self._analyze_trajectory_fast(
                    universe, first_res, last_res, topology, stride, include_waters, water_mode, solvate_protein, solvate_radius, water_names
                )
            else:
                return self._analyze_trajectory(
                    universe, first_res, last_res, topology, stride, water_names, water_mode, ca_only, solvate_protein, solvate_radius
                )
    '''    
    DELETE EVERYTHING HERE AFTER TESTING 
    def _compute_water_density_sites(self,
                                     universe: Universe,
                                     source_file: str, 
                                     water_names: set[str], 
                                     output_name: str = 'density_clusters') -> np.ndarray:
        """
        Calculate density of water positions, output density file, calculate hotspots from densities, and output PDB file corresponding to cluster hotspots.

        Parameters
        ----------
        universe: MDAnalysis universe object
        water_name : str
            Resnames for water
        water_oxygen : str
            Atom name for water oxygens
        output_name : str
            Basename for output file (will automatically be given the .dx extension)
        
        Returns
        -------
        array-like
            Coordinates of density hotspots
        """
        import MDAnalysis as mda
        from MDAnalysis.analysis import align, density
        from gridData import Grid
        import scipy.ndimage as ndimage
        import subprocess

        avg = align.AverageStructure(universe, universe, select='name CA').run()
        avg_universe = avg.results.universe
        align.AlignTraj(universe, avg_universe, select='name CA', filename='tmp.dcd', in_memory=False).run()

        u = mda.Universe(source_file, 'tmp.dcd')
        #u = universe.load_new('tmp.dcd')

        ag = u.select_atoms(f'protein') #Make more general later
        ag.write(f'{output_name}_aligned.pdb') #Change this to a user-given path

        ow = u.select_atoms(f"(resname {' '.join([f for f in water_names])} and name O*) and (sphzone 12.0 protein)")

        logger.info(f'Using {len(ow)} water molecules for density analysis')
        D = density.DensityAnalysis(ow, delta=1.0)
        D.run()
        D.results.density.convert_density('TIP3P')
        D.density.export(f"density.dx", type='double')

        grid = Grid("density.dx")
        data = grid.grid
        origin = np.array(grid.origin)
        delta = np.array(grid.delta)

        neighborhood = np.ones((3,3,3))
        local_max = (data == ndimage.maximum_filter(data, footprint=neighborhood))
        hotspot_indices = np.argwhere(local_max & (data > 1.5))
        
        hotspot_coords = np.array([origin + idx * delta for idx in hotspot_indices])
        with open(f"{output_name}.pdb", 'w') as FILE: #Change this to a user-given path
            for i, (x,y,z) in enumerate(hotspot_coords, start=1):
                FILE.write(f"ATOM{i+100:5d}  O   HOH     ATOM{i+100:5d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O  \n")

        subprocess.run(["rm", "tmp.dcd"], check=True) #Remove temporary dcd
        return hotspot_coords
    
    def _assign_waters_to_sites(self, water_positions, site_centroids, cutoff):
        """
        Assign water positions to cluster centers by distance

        Returns a dict mapping water_index -> list of site_indices within cutoff.
        Waters with no site within cutoff are excluded from the result.
        """
        if len(site_centroids) == 0:
            return {}
        
        # distance_array expects 2D inputs: (n, 3) and (m, 3)
        water_positions = np.atleast_2d(water_positions)
        site_centroids = np.atleast_2d(site_centroids)
        
        dists = distance_array(water_positions, site_centroids)  # shape (n_waters, n_sites)
        
        assignments = {}
        for water_idx, water_dists in enumerate(dists):
            site_indices = np.where(water_dists < cutoff)[0]
            if len(site_indices) > 0:
                assignments[water_idx] = site_indices.tolist()
        
        return assignments
    '''
    def _build_individual_water_ranges(self, residue_ranges, water_resids_frame, protein_offset):
        """Build frame residue ranges for waters"""
        frame_residue_ranges = dict(residue_ranges)  # copy protein ranges
        for res_num in np.unique(water_resids_frame):
            res_idx = np.where(water_resids_frame == res_num)[0] + protein_offset
            frame_residue_ranges[res_num] = res_idx
        return frame_residue_ranges
    
    def _build_clustered_water_ranges(self, residue_ranges, water_positions, water_resids_frame, 
                                   protein_offset, site_centroids, cutoff, WATER_SITE_OFFSET):
        """Build frame residue ranges grouping waters by density site"""
        frame_residue_ranges = dict(residue_ranges)  # copy protein ranges
        assignments = watcon_clustering.assign_waters_to_sites(water_positions, site_centroids, cutoff)
        
        site_atom_buckets = {}
        for water_idx, site_indices in assignments.items():
            atom_indices = np.where(water_resids_frame == water_resids_frame[water_idx])[0] + protein_offset
            for site_id in site_indices:
                mapped_id = WATER_SITE_OFFSET + site_id
                if mapped_id not in site_atom_buckets:
                    site_atom_buckets[mapped_id] = []
                site_atom_buckets[mapped_id].extend(atom_indices.tolist())
        
        for mapped_id, atom_indices in site_atom_buckets.items():
            frame_residue_ranges[mapped_id] = np.array(atom_indices)
        
        return frame_residue_ranges

    def _analyze_single_frame(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        source_file: str,
        water_names: dict = None,
        ca_only: bool = True,
        solvate_protein: bool = False,
        solvate_radius: float = 8.0
    ) -> ContactResult:
        """Analyze a single frame/structure."""

        if solvate_protein:
            available_residues = universe.select_atoms(f"sphzone {solvate_radius} protein").residues.resids
        else:
            available_residues = range(first_res, last_res+1)

        # Get candidate residue pairs
        residue_pairs = self._get_candidate_pairs(universe, available_residues, ca_only, water_names)
        
        # Detect interactions
        all_interactions = []
        for res1, res2, label in residue_pairs:
            if label == "WAT":
                interactions = self._detect_water_interactions(res1, res2, universe)
            else:
                interactions = self._detect_interactions(res1, res2, universe)
            all_interactions.extend(interactions)
        
        logger.debug(f"Num interactions {len(all_interactions)}")
        return ContactResult(
            interactions=all_interactions,
            scores=None,
            scoring_type=self.scorer.name,
            source_file=source_file,
            metadata={
                "first_res": first_res,
                "last_res": last_res,
                "n_residue_pairs_tested": len(residue_pairs),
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
        water_mode: str = 'individual',
        ca_only: bool = True,
        solvate_protein: bool = True,
        solvate_radius: float = 8.0, 
    ) -> ContactResult:
        """Analyze multiple frames in a trajectory (slow, detailed method)."""
        n_frames = len(universe.trajectory)
        


        # Storage for all frame results
        all_interactions_by_frame: List[List[DetectedInteraction]] = []
        
        for idx, ts in enumerate(universe.trajectory):
            if idx % stride != 0:
                continue

            if solvate_protein:
                available_residues = universe.select_atoms(f"sphzone {solvate_radius} protein", updating=True).residues.resids #This needs to be inside the loop to make sure it updates
            else:
                available_residues = range(first_res, last_res+1)
            residue_pairs = self._get_candidate_pairs(universe, available_residues, ca_only, water_names)

            logger.debug(f"residue pairs for frame {idx}: {len(residue_pairs)}")
            frame_interactions = []
            for res1, res2, label in residue_pairs:
                if label == "WAT":
                    interactions = self._detect_water_interactions(res1, res2, universe)
                else:
                    interactions = self._detect_interactions(res1, res2, universe)
                frame_interactions.extend(interactions)
            
            
            all_interactions_by_frame.append(frame_interactions)
            logger.debug(f"Num interactions {len(frame_interactions)}")
        # Combine interactions from all frames
        unique_interactions = self._get_unique_interactions(all_interactions_by_frame)
        
        # Build score matrix
        scores_data = {}
        for interaction in unique_interactions:
            label = interaction.to_string()
            scores_data[label] = []
            
            for frame_interactions in all_interactions_by_frame:
                # Check if this interaction was found in this frame
                found = any(
                    i.res1_num == interaction.res1_num and
                    i.res2_num == interaction.res2_num and
                    i.interaction_type == interaction.interaction_type and
                    i.res1_part == interaction.res1_part and
                    i.res2_part == interaction.res2_part
                    for i in frame_interactions
                )
                scores_data[label].append(1.0 if found else 0.0)
        
        scores_df = pd.DataFrame(scores_data)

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
            },
        )
    
    def _analyze_trajectory_fast(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        source_file: str,
        stride: int = 1,
        include_waters: bool = False,
        water_mode: str = 'individual',
        solvate_protein: bool = True,
        solvate_radius: float = 8.0,
        water_names: dict = None
    ) -> ContactResult:
        """
        Fast vectorized trajectory analysis (KIF-style).
        
        This method is much faster than the detailed method because:
        1. H-bond analysis is run once upfront for the entire trajectory
        2. Heavy atom distances are calculated vectorized per frame
        3. Contact scoring uses the PyContact sigmoid function
        4. Pi-pi and cation-pi are detected only for relevant residue pairs
        
        Interaction types detected: salt bridge, hbond, hydrophobic, pi-pi, cation-pi, vdw.

        We can/should parallelize using joblib


        """
        cutoff = 1.0 #Hardcoded water distance clustering cutoff. Modify to be reasonable and user-tunable
        CLUSTER_HBOND_DIST = 3.5 #Hardcoded cluster-cluster hbond distance. Modify to be reasonable and user-tunable 

        def get_residue_ranges(universe, first_res):
            """Compute residue ranges"""
            # Build residue name lookup
            residue_names = {}
            for res in universe.residues:
                residue_names[res.resid] = res.resname.capitalize()
            
            # Build residue ranges (which atoms belong to which residue)
            protein_resids = protein_heavy.resids
            residue_ranges = {}
            for res_num in range(first_res, biggest_res + 1):
                res_idx = np.where(protein_resids == res_num)[0]
                if len(res_idx) > 0:
                    residue_ranges[res_num] = res_idx
            
            # Pre-identify aromatic and cationic residues for pi-pi and cation-pi detection
            aromatic_residues = set()
            cationic_residues = set()
            for res_num, res_name in residue_names.items():
                if first_res <= res_num <= biggest_res:
                    res_upper = res_name.upper()
                    if res_upper in AROMATIC_RESIDUES:
                        aromatic_residues.add(res_num)
                    if res_upper in CATIONIC_RESIDUES:
                        cationic_residues.add(res_num)
            
            # Pre-compute candidate pi-pi pairs (both aromatic)
            pipi_candidate_pairs = set()
            for r1 in aromatic_residues:
                for r2 in aromatic_residues:
                    if r2 > r1 and abs(r2 - r1) >= self.min_sequence_separation:
                        pipi_candidate_pairs.add((r1, r2))
            
            # Pre-compute candidate cation-pi pairs (one cationic, one aromatic)
            catpi_candidate_pairs = set()
            for cat in cationic_residues:
                for aro in aromatic_residues:
                    if abs(aro - cat) >= self.min_sequence_separation:
                        pair = (min(cat, aro), max(cat, aro))
                        catpi_candidate_pairs.add(pair)

            return residue_names, residue_ranges, aromatic_residues, cationic_residues, pipi_candidate_pairs, catpi_candidate_pairs

        def process_frame_scores(res_arr, frame_residue_ranges, heavy_atom_dists, protein_resids, frame_idx):
            """Calculate all contact scores"""
            for res1 in res_arr:
                if res1 not in frame_residue_ranges:
                    continue
                res1_range = frame_residue_ranges[res1]
                res_dists = heavy_atom_dists[res1_range]
                
                for res2 in res_arr:
                    if res1 in protein_resids and res2 in protein_resids:
                        if abs(res2-res1) < self.min_sequence_separation :
                            continue
                    if res2 not in frame_residue_ranges:
                        continue
                    res2_range = frame_residue_ranges[res2]
                    res_res_dists = res_dists[:, res2_range]
                    
                    # Skip if minimum distance > cutoff (no contact)
                    if res_res_dists.min() > MAX_HEAVY_DIST:
                        continue
                    # Score the contact using PyContact sigmoid
                    contact_score = self._score_residue_contact(res_res_dists)
                    pair = (min(res1, res2), max(res1, res2))

                    if pair not in all_contact_scores:
                        all_contact_scores[pair] = trajectory_of_zeros.copy()
                        all_contact_min_dists[pair] = trajectory_of_zeros.copy()

                    all_contact_scores[pair][frame_idx] = contact_score
                    all_contact_min_dists[pair][frame_idx] = res_res_dists.min()
            return all_contact_scores, all_contact_min_dists
        
        def process_geometric_checks(universe, 
                                     trajectory_of_zeros,
                                     pipi_candidate_pairs, 
                                     pipi_detector,
                                     catpi_candidate_pairs,
                                     catpi_detector):
            """Detect pi-pi interactions for candidate pairs (geometric check)"""
            if pipi_detector and pipi_candidate_pairs:
                for (r1, r2) in pipi_candidate_pairs:
                    result = pipi_detector.detect(r1, r2, universe) #This will add distances and occupancies
                    if result:
                        if (r1, r2) not in pipi_detections:
                            pipi_detections[(r1, r2)] = trajectory_of_zeros.copy()
                        pipi_detections[(r1, r2)][frame_idx] = 1.0
            
            # Detect cation-pi interactions for candidate pairs (geometric check)
            if catpi_detector and catpi_candidate_pairs:
                for (r1, r2) in catpi_candidate_pairs:
                    result = catpi_detector.detect(r1, r2, universe) #This will add distances and occupancies
                    if result:
                        if (r1, r2) not in catpi_detections:
                            catpi_detections[(r1, r2)] = trajectory_of_zeros.copy()
                        catpi_detections[(r1, r2)][frame_idx] = 1.0
            return pipi_detections, catpi_detections
            

        n_frames = len(universe.trajectory)
        trajectory_length = (n_frames + stride - 1) // stride
        

         # Get the maximum residue in the protein
        biggest_protein_res = max(universe.select_atoms("name CA").resids)
        biggest_res = min(last_res, biggest_protein_res)

        # I don't understand why we are doing this instead of using the given last_res
        protein_heavy = universe.select_atoms(f"not name H* and resid {first_res}-{biggest_res}")


        if include_waters:
            if solvate_protein:
                water_heavy = universe.select_atoms(
                    f"resname {' '.join([f for f in water_names])} and not name H* and sphzone {solvate_radius} protein",
                    updating=True
                )
            else:
                water_heavy = universe.select_atoms(f"resname {' '.join([f for f in water_names])} and not name H*")

        # No qualifying atoms
        if len(protein_heavy) and len(water_heavy) == 0:
            return ContactResult(
                interactions=[],
                scores=pd.DataFrame(),
                scoring_type=self.scorer.name,
                source_file=source_file,
                metadata={"first_res": first_res, "last_res": last_res, "n_frames": 0},
            )
        
        if include_waters and water_mode == "clustered":
            logger.info("Computing water density sites...")
            site_centroids = watcon_clustering.compute_water_density_sites(universe, source_file, water_names)
            logger.info(f"Found {len(site_centroids)} water density sites")
            WATER_SITE_OFFSET = 100000

        residue_names, residue_ranges, aromatic_residues, cationic_residues, pipi_candidate_pairs, catpi_candidate_pairs = get_residue_ranges(universe, first_res)

        logger.info(f"Found {len(aromatic_residues)} aromatic residues, {len(cationic_residues)} cationic residues")
        logger.info(f"Pi-pi candidate pairs: {len(pipi_candidate_pairs)}, Cation-pi candidate pairs: {len(catpi_candidate_pairs)}")
        
        # Run H-bond analysis upfront for entire trajectory
        logger.info("Running H-bond analysis on trajectory...")
        hbond_map = self._determine_hbond_pairs_fast(universe, stride)


        # Optionally, include waters. This maybe should be combined into _determine_hbond_pairs_fast, but keeping separate for now
        if include_waters:
            logger.info("Running water-region H-bond analysis...")
            water_hbond_map = self._determine_water_region_hbond_pairs(
                universe, water_names, solvate_protein, stride=stride, solvate_radius=solvate_radius
            )
            # Merge water-involving H-bonds into main set
            hbond_map.update(water_hbond_map)
    
        hbond_pairs = hbond_map.keys()
        logger.info(f"Found {len(hbond_pairs)} H-bond pairs")

        # Initialize pi-pi and cation-pi detectors
        pipi_detector = self.detectors.get(InteractionType.PI_PI)
        catpi_detector = self.detectors.get(InteractionType.CATION_PI)
        
        # Storage for pi-pi and cation-pi detections (binary per frame)
        pipi_detections: Dict[Tuple[int, int], np.ndarray] = {}
        catpi_detections: Dict[Tuple[int, int], np.ndarray] = {}
        
        # Process each frame
        print(f"Analyzing contacts across {trajectory_length} frames...")
        all_contact_scores: Dict[Tuple[int, int], np.ndarray] = {}
        all_contact_min_dists: Dict[Tuple[int, int], np.ndarray] = {}  


        # Clustered water storage — populated per frame from individual water contacts
        clustered_contact_scores: Dict[Tuple[int, int], np.ndarray] = {}
        clustered_contact_min_dists: Dict[Tuple[int, int], np.ndarray] = {}
        clustered_pair_to_water_resids: Dict[Tuple[int, int], Set[int]] = {}

        trajectory_of_zeros = np.zeros(trajectory_length)

        #Loop through trajectory and add interactions
        frame_idx = 0
        for idx, _ in enumerate(universe.trajectory):

            if idx % stride != 0:
                continue

            if include_waters:
                water_positions = water_heavy.positions
                water_resids_frame = water_heavy.resids
                protein_offset = len(protein_heavy)

                # Always use individual ranges for the core scoring
                frame_residue_ranges = self._build_individual_water_ranges(
                    residue_ranges, water_resids_frame, protein_offset
                )
                all_heavy_positions = np.vstack((protein_heavy.positions, water_positions))
                res_arr = np.unique(np.concatenate((protein_heavy.resids, water_resids_frame)))

            else:
                frame_residue_ranges = residue_ranges
                all_heavy_positions = protein_heavy.positions
                res_arr = np.unique(protein_heavy.resids)
            # Calculate all heavy atom distances for this frame (vectorized)
            """
            if include_waters:
                # water_heavy is updating — re-evaluate positions and resids each frame
                water_positions = water_heavy.positions      # snapshot this frame
                water_resids_frame = water_heavy.resids      # snapshot this frame
                protein_offset = len(protein_heavy)

                # Rebuild water ranges each frame with current offset
                frame_residue_ranges = dict(residue_ranges)  # copy protein ranges
                for res_num in np.unique(water_resids_frame):
                    res_idx = np.where(water_resids_frame == res_num)[0] + protein_offset
                    frame_residue_ranges[res_num] = res_idx

                all_heavy_positions = np.vstack((protein_heavy.positions, water_positions))
                res_arr = np.unique(np.concatenate((protein_heavy.resids, water_resids_frame)))
            """
            heavy_atom_dists = distance_array(
                all_heavy_positions,
                all_heavy_positions,
            )
            protein_resids = protein_heavy.resids
            res_arr = np.unique(np.concatenate((protein_resids, water_heavy.resids)))
                       # Check all residue pairs for distance-based contacts

            #Get scores
            all_contact_scores, all_contact_min_dists = process_frame_scores(res_arr, frame_residue_ranges, heavy_atom_dists, protein_resids, frame_idx)
            #Detect pi-pi and cat-pi pairs
            pipi_detections, catpi_detections = process_geometric_checks(universe, trajectory_of_zeros, pipi_candidate_pairs, pipi_detector, catpi_candidate_pairs, catpi_detector)

            # After scoring, remap water contacts to cluster sites for this frame
            if include_waters and water_mode == "clustered":
                assignments = watcon_clustering.assign_waters_to_sites(water_positions, site_centroids, cutoff)

                # Build reverse lookup: water_resid -> site_ids for this frame
                water_idx_to_resid = {i: water_resids_frame[i] for i in range(len(water_resids_frame))}

                for water_idx, site_ids in assignments.items():
                    water_resid = water_idx_to_resid[water_idx]
                    for site_id in site_ids:
                        mapped_id = WATER_SITE_OFFSET + site_id

                        # Find contacts this water was involved in this frame
                        for (r1, r2), scores in all_contact_scores.items():
                            if r1 != water_resid and r2 != water_resid:
                                continue
                            if scores[frame_idx] == 0:
                                continue
                            protein_res = r2 if r1 == water_resid else r1
                            cluster_pair = (min(protein_res, mapped_id), max(protein_res, mapped_id))

                            if cluster_pair not in clustered_contact_scores:
                                clustered_contact_scores[cluster_pair] = trajectory_of_zeros.copy()
                                clustered_contact_min_dists[cluster_pair] = trajectory_of_zeros.copy()
                                clustered_pair_to_water_resids[cluster_pair] = set()

                            clustered_contact_scores[cluster_pair][frame_idx] = scores[frame_idx]
                            clustered_contact_min_dists[cluster_pair][frame_idx] = all_contact_min_dists[(r1, r2)][frame_idx]
                            clustered_pair_to_water_resids[cluster_pair].add(water_resid)
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"  Processed {frame_idx}/{trajectory_length} frames...")
        

        # Use clustered scores for result building if in clustered mode,
        # otherwise use the raw individual scores
        if include_waters and water_mode == "clustered":
            scores_for_result = clustered_contact_scores
            dists_for_result = clustered_contact_min_dists
            # Populate residue_names for cluster site IDs
            for (r1, r2) in clustered_contact_scores:
                if r1 >= WATER_SITE_OFFSET:
                    residue_names[r1] = "Clu"
                if r2 >= WATER_SITE_OFFSET:
                    residue_names[r2] = "Clu"
        else:
            scores_for_result = all_contact_scores
            dists_for_result = all_contact_min_dists

        # Convert to labeled contacts with interaction types
        print("Determining interaction types...")
        contact_labels_scores = {}
        interactions = []
        
        # Track which pairs have pi-pi or cation-pi interactions
        pipi_pairs = set(pipi_detections.keys())
        catpi_pairs = set(catpi_detections.keys())

        if water_mode == 'clustered':
            for site_key in [k for k in all_contact_scores if k[0] >= WATER_SITE_OFFSET or k[1] >= WATER_SITE_OFFSET]:
                r1, r2 = site_key
                if r1 >= WATER_SITE_OFFSET:
                    residue_names[r1] = "CLU" #Identify cluster
                if r2 >= WATER_SITE_OFFSET:
                    residue_names[r2] = "CLU"

        for (res1, res2), contact_scores in scores_for_result.items():

            # Skip water-water interactions (individual water to cluster)
            is_water1 = res1 not in protein_resids
            is_water2 = res2 not in protein_resids
            if is_water1 and is_water2:
                continue
             #for (res1, res2), contact_scores in all_contact_scores.items():
            # Filter out negligible interactions
            avg_score = contact_scores.mean()
            if avg_score < 0.1:
                continue
            
            res1_name = residue_names.get(res1, "UNK")
            res2_name = residue_names.get(res2, "UNK")
            
            # Determine interaction type (check pi-pi and cation-pi first)
            if (res1, res2) in pipi_pairs:
                int_type = InteractionType.PI_PI
            elif (res1, res2) in catpi_pairs:
                int_type = InteractionType.CATION_PI
            elif res1 >= WATER_SITE_OFFSET or res2 >= WATER_SITE_OFFSET:
                # Check if any contributing water resids formed hbonds with the protein residue
                protein_res = res2 if res1 >= WATER_SITE_OFFSET else res1
                water_resids_for_pair = clustered_pair_to_water_resids.get((res1, res2), set())
                is_hbond = any(
                    (min(w, protein_res), max(w, protein_res)) in hbond_pairs
                    for w in water_resids_for_pair
                )
                int_type = InteractionType.HBOND if is_hbond else InteractionType.VDW
            else:
                int_type = self._determine_interaction_type_fast(
                    res1, res2, res1_name, res2_name, hbond_pairs
                )
            
            if int_type == InteractionType.HBOND:
                if res1 >= WATER_SITE_OFFSET or res2 >= WATER_SITE_OFFSET:
                    # Find a real water resid that contributed to this cluster pair
                    # and use its hbond parts for the protein residue side
                    protein_res = res2 if res1 >= WATER_SITE_OFFSET else res1
                    water_resids_for_pair = clustered_pair_to_water_resids.get((res1, res2), set())
                    res1_part, res2_part = 'sc', 'sc'  
                    for w in water_resids_for_pair:
                        real_pair = (min(w, protein_res), max(w, protein_res))
                        if real_pair in hbond_map:
                            parts = hbond_map[real_pair]
                            # Assign parts correctly depending on ordering
                            if protein_res < w:
                                res1_part, res2_part = parts[0], 'sc'
                            else:
                                res1_part, res2_part = 'sc', parts[1]
                            break
                else:
                    pair = (min(res1, res2), max(res1, res2))
                    res1_part, res2_part = hbond_map.get(pair, ('sc', 'sc'))
            else:
                res1_part, res2_part = 'sc', 'sc'

            # Create contact label
            contact_label = f"{res1_name.upper()}{res1} {res2_name.upper()}{res2} {int_type.to_string()} {res1_part}-{res2_part}"
            contact_labels_scores[contact_label] = contact_scores
            
            #distances_cur = all_contact_min_dists[(res1, res2)]
            distances_cur = dists_for_result[(res1, res2)]
            min_dist = distances_cur[distances_cur > 0].min()   

            # Create DetectedInteraction object
            interaction = DetectedInteraction(
                res1_name=res1_name.upper(),
                res1_num=res1,
                res2_name=res2_name.upper(),
                res2_num=res2,
                res1_part=res1_part,
                res2_part=res2_part,
                distance=min_dist, 
                interaction_type=int_type,
            )
            interactions.append(interaction)
        
        # Add any pi-pi or cation-pi interactions that weren't caught by distance scoring
        # (in case they have low sigmoid scores but valid geometric interactions)
        for (res1, res2), detection_scores in pipi_detections.items():
            if (res1, res2) not in all_contact_scores or all_contact_scores[(res1, res2)].mean() < 0.1:
                if detection_scores.mean() >= 0.1:  # At least 10% occupancy
                    res1_name = residue_names.get(res1, "UNK")
                    res2_name = residue_names.get(res2, "UNK")
                    contact_label = f"{res1}{res1_name.upper()}-{res2}{res2_name.upper()}_pipi"
                    contact_labels_scores[contact_label] = detection_scores
                    distances_cur = all_contact_min_dists[(res1, res2)]
                    min_dist = distances_cur[distances_cur > 0].min()
                    interaction = DetectedInteraction(
                        res1_name=res1_name.upper(),
                        res1_num=res1,
                        res2_name=res2_name.upper(),
                        res2_num=res2,
                        distance=min_dist,
                        interaction_type=InteractionType.PI_PI,
                    )
                    interactions.append(interaction)
        
        for (res1, res2), detection_scores in catpi_detections.items():
            if (res1, res2) not in all_contact_scores or all_contact_scores[(res1, res2)].mean() < 0.1:
                if detection_scores.mean() >= 0.1:  # At least 10% occupancy
                    res1_name = residue_names.get(res1, "UNK")
                    res2_name = residue_names.get(res2, "UNK")
                    contact_label = f"{res1}{res1_name.upper()}-{res2}{res2_name.upper()}_cationpi"
                    contact_labels_scores[contact_label] = detection_scores
                    distances_cur = all_contact_min_dists[(res1, res2)]
                    min_dist = distances_cur[distances_cur > 0].min()   
                    interaction = DetectedInteraction(
                        res1_name=res1_name.upper(),
                        res1_num=res1,
                        res2_name=res2_name.upper(),
                        res2_num=res2,
                        distance=min_dist,
                        interaction_type=InteractionType.CATION_PI,
                    )
                    interactions.append(interaction)


        if include_waters and water_mode == "clustered":
            print("Determining cluster-cluster interactions...")
            site_ids = [k for k in residue_names if k >= WATER_SITE_OFFSET]
            
            for i, site1 in enumerate(site_ids):
                for site2 in site_ids[i+1:]:
                    c1 = site_centroids[site1 - WATER_SITE_OFFSET]
                    c2 = site_centroids[site2 - WATER_SITE_OFFSET]
                    dist = np.linalg.norm(c1 - c2)
                    
                    if dist > CLUSTER_HBOND_DIST:
                        continue
                    
                    contact_label = f"CLU{site1}-CLU{site2}-hbond-sc-sc"
                    # NaN array same length as other score arrays
                    contact_labels_scores[contact_label] = np.full(trajectory_length, np.nan)
                    
                    interaction = DetectedInteraction(
                        res1_name="CLU",
                        res1_num=site1,
                        res2_name="CLU",
                        res2_num=site2,
                        res1_part='sc',
                        res2_part='sc',
                        distance=dist,
                        interaction_type=InteractionType.HBOND,
                    )
                    interactions.append(interaction)
                    
        scores_df = pd.DataFrame(contact_labels_scores)
        print(f"Found {len(interactions)} contacts (including {len(pipi_pairs)} pi-pi, {len(catpi_pairs)} cation-pi)")

        return ContactResult(
            interactions=interactions,
            scores=scores_df,
            scoring_type=self.scorer,
            source_file=source_file,
            metadata={
                "first_res": first_res,
                "last_res": last_res,
                "n_frames": n_frames,
                "stride": stride,
                "frames_analyzed": trajectory_length,
                "method": "fast",
                "pipi_pairs_detected": len(pipi_pairs),
                "catpi_pairs_detected": len(catpi_pairs),
            },
        )
    
    def _determine_hbond_pairs_fast(
        self, 
        universe: Universe, 
        stride: int = 1
    ) -> Set[Tuple[int, int]]:
        """
        Run hydrogen bonding analysis on trajectory to find H-bond pairs.
        
        Returns set of (res1, res2) tuples that form H-bonds at any point.
        """

        universe.atoms.guess_bonds() # We need this if bond information isn't present, which it isn't always

        hbonds = HBA(universe=universe)

        hbonds.hydrogens_sel = hbonds.guess_hydrogens("protein") #This should be able to include more custom residues
        hbonds.acceptors_sel = hbonds.guess_acceptors("protein")
    
        # Create frame indices for stride
        frame_indices = list(range(0, len(universe.trajectory), stride))
        hbonds.run(frames=frame_indices)
        
        hbond_results = hbonds.results.hbonds
        
        hbond_map: Dict[Tuple[int, int], Tuple[str, str]] = {}
        for observation in hbond_results:

            donor_atom = int(observation[1])
            acceptor_atom = int(observation[3])

            donor_resid = universe.atoms[donor_atom].resid
            acceptor_resid = universe.atoms[acceptor_atom].resid
            donor_name = universe.atoms[donor_atom].name
            acceptor_name = universe.atoms[acceptor_atom].name
            donor_part = "mc" if donor_name == "N" else "sc"
            acceptor_part = "mc" if acceptor_name in ["O", "OXT"] else "sc"   
            # Store as sorted tuple for consistent lookup
            pair, parts = zip(*sorted([(donor_resid, donor_part),(acceptor_resid, acceptor_part)]))
            pair, parts = zip(*sorted([
                (donor_resid, donor_part),
                (acceptor_resid, acceptor_part)
            ]))

            hbond_map[pair] = parts

        return hbond_map
        #except Exception as e:
        #    warnings.warn(f"H-bond analysis failed: {e}. Continuing without H-bond detection.")
        #    return set()
    
    def _determine_water_region_hbond_pairs(
        self,
        universe: Universe,
        water_names: set,
        solvate_protein: bool,
        stride: int = 1,
        solvate_radius: float = 8.0,
    ) -> Set[Tuple[int, int]]:
        """
        Detect H-bonds involving waters near the protein.
        
        Includes:
            - Protein–water
            - Water–water
        
        Only considers waters within `solvate_radius` of the protein.
        
        Returns:
            Set of (res1, res2) residue ID tuples forming H-bonds.
        """

        hbonds = HBA(universe=universe)

        # Restrict to protein + nearby waters
        if solvate_protein:
            selection = f"(protein or (resname {' '.join([f for f in water_names])} and sphzone {solvate_radius} protein))"
        else:
            selection = f"(protein or (resname {' '.join([f for f in water_names])})"

        hbonds.hydrogens_sel = hbonds.guess_hydrogens(selection)
        hbonds.acceptors_sel = hbonds.guess_acceptors(selection)

        frame_indices = list(range(0, len(universe.trajectory), stride))
        hbonds.run(frames=frame_indices)

        hbond_results = hbonds.results.hbonds

        hbond_map: Dict[Tuple[int, int], Tuple[str, str]] = {}

        for obs in hbond_results:
            donor_resid = universe.atoms[int(obs[1])].resid
            acceptor_resid = universe.atoms[int(obs[3])].resid
            donor_atom = universe.atoms[int(obs[1])].name
            acceptor_atom = universe.atoms[int(obs[3])].name
            donor_part = "mc" if donor_atom == "N" else "sc"
            acceptor_part = "mc" if acceptor_atom in ["O", "OXT"] else "sc"
            # Store sorted tuples for consistent lookup
            pair, parts = zip(*sorted([
                (donor_resid, donor_part),
                (acceptor_resid, acceptor_part)
            ]))

            hbond_map[pair] = parts
        return hbond_map

        #except Exception as e:
        #    warnings.warn(f"Water-region H-bond analysis failed: {e}. Continuing without water H-bond detection.")
        #    return set()

    def _determine_interaction_type_fast(
        self,
        res1_id: int,
        res2_id: int,
        res1_name: str,
        res2_name: str,
        hbond_pairs: Set[Tuple[int, int]],
    ) -> InteractionType:
        """Determine interaction type for a residue pair (fast method)."""
        res1_upper = res1_name.upper()
        res2_upper = res2_name.upper()
        
        # Salt bridge recognition
        if (res1_upper in POSITIVE_SB_RESIDUES and res2_upper in NEGATIVE_SB_RESIDUES) or \
           (res1_upper in NEGATIVE_SB_RESIDUES and res2_upper in POSITIVE_SB_RESIDUES):
            return InteractionType.SALT_BRIDGE
        
        # Hydrogen bond recognition
        pair = (min(res1_id, res2_id), max(res1_id, res2_id))
        if pair in hbond_pairs:
            return InteractionType.HBOND
        
        # Hydrophobic recognition
        if res1_upper in HYDROPHOBIC_RESIDUES and res2_upper in HYDROPHOBIC_RESIDUES:
            return InteractionType.HYDROPHOBIC
        
        # Default to VDW/Other
        return InteractionType.VDW
    
    def _score_residue_contact(
        self, 
        res_res_dists: np.ndarray, 
        dist_cut: float = 6.0
    ) -> float:
        """
        Score the "strength" of a pair of residues based on their atomic distances.
        
        Uses the PyContact sigmoid scoring function.
        """
        # Vectorized sigmoid calculation
        mask = res_res_dists <= dist_cut
        if not mask.any():
            return 0.0
        
        valid_dists = res_res_dists[mask]
        scores = 1.0 / (1.0 + np.exp(5.0 * (valid_dists - 4.0)))
        return round(scores.sum(), 4)
    
    def _get_candidate_pairs(
        self,
        universe: Universe,
        residues: list,
        ca_only: bool,
        water_names: dict
    ) -> List[Tuple[int, int]]:
        """Get candidate residue pairs based on CA distance pre-filtering."""

        selection = f"resid {' '.join(map(str, residues))}"
        if ca_only:
            # Select CA atoms
            ag_atoms = universe.select_atoms(
                f"name CA and {selection}"
            )
        else:
            # Select all heavy atoms
            ag_atoms = universe.select_atoms(
                f"not name H* and {selection}"
            )

        if len(ag_atoms) == 0:
            return []
        logger.debug(f"Selected {len(ag_atoms)} atoms for candidate pair analysis")

        # Calculate atom distances
        ag_dists = distance_array(ag_atoms.positions, ag_atoms.positions)
        
        # Get residue numbers
        ag_resids = ag_atoms.resids
        ag_resnames = ag_atoms.resnames

        # Find pairs within distance cutoff and sequence separation
        pairs = []
        n_residues = len(ag_resids)
        
        for i in range(n_residues):
            for j in range(i + 1, n_residues):
                if ag_resids[i] == ag_resids[j]: # Make sure not the same residue
                    continue
                res1, res2 = int(ag_resids[i]), int(ag_resids[j])
                
                # Check sequence separation
                if abs(res2 - res1) < self.min_sequence_separation:
                    continue
                
                # Check CA distance
                if ag_dists[i, j] > self.max_ca_distance:
                    continue
                if ag_resnames[i] in water_names or ag_resnames[j] in water_names: #Label water interactions to make sure that only HBonds are calculated
                    label='WAT'
                else:
                    label='PROT'
                pair = (min(res1, res2), max(res1, res2), label)
                
                pairs.append(pair)
        return pairs
    
    def _detect_interactions(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
    ) -> List[DetectedInteraction]:
        """Detect all interactions between two residues."""
        interactions = []
        found_specific = False
        
        # Priority order for detection (VDW is fallback)
        priority_order = [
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
            result = detector.detect(res1_num, res2_num, universe)
            
            if result:
                interactions.extend(result)
                found_specific = True
        
        # VDW as fallback if no specific interactions found
        if not found_specific and InteractionType.VDW in self.detectors:
            vdw_detector = self.detectors[InteractionType.VDW]
            result = vdw_detector.detect(res1_num, res2_num, universe)
            if result:
                interactions.extend(result)
        
        return interactions
    
    def _detect_water_interactions(
            self,
            res1_num: int,  
            res2_num: int,
            universe: Universe,) -> List[DetectedInteraction]:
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
        result = detector.detect(res1_num, res2_num, universe)

        if result:
            interactions.extend(result)

        return interactions


    def _get_unique_interactions(
        self,
        all_frame_interactions: List[List[DetectedInteraction]],
    ) -> Set[DetectedInteraction]:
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

