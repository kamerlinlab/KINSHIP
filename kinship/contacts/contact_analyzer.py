"""
Main contact analyzer for KINSHIP.

Provides unified interface for contact analysis with both discrete and continuous scoring.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple, Union, TYPE_CHECKING
from pathlib import Path
import numpy as np
import pandas as pd
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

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


# Pre-filtering constants
MAX_CA_DIST = 20.0  # Maximum CA-CA distance to consider
MIN_SEQ_SEPARATION = 3  # Minimum sequence separation between residues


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
        
        Returns:
            Dictionary mapping interaction labels to occupancies.
        """
        if self.scores is None:
            return {i.to_string(): 1.0 for i in self.interactions}
        
        occupancies = {}
        for col in self.scores.columns:
            if self.scoring_type == "binary":
                occupancies[col] = (self.scores[col] > 0).mean()
            else:
                occupancies[col] = (self.scores[col] > 0).mean()
        return occupancies
    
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
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert interactions to a summary DataFrame."""
        data = []
        occupancies = self.get_occupancies()
        
        for interaction in self.interactions:
            data.append({
                "res1_name": interaction.res1_name,
                "res1_num": interaction.res1_num,
                "res2_name": interaction.res2_name,
                "res2_num": interaction.res2_num,
                "interaction_type": interaction.interaction_type.to_string(),
                "res1_part": interaction.res1_part,
                "res2_part": interaction.res2_part,
                "distance": interaction.distance,
                "occupancy": occupancies.get(interaction.to_string(), 1.0),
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
        from kinship.core.interaction_network import Interaction
        from kinship.core.simple_network import SimpleInteractionNetwork
        
        if name is None:
            name = Path(self.source_file).stem if self.source_file else "ContactNetwork"
        
        network = SimpleInteractionNetwork(name=name)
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
    ) -> ContactResult:
        """
        Analyze contacts in a structure or trajectory.
        
        Args:
            topology: Path to topology/structure file (PDB, GRO, etc.).
            trajectory: Optional path to trajectory file (XTC, DCD, etc.).
            first_res: First residue to analyze (default: first in structure).
            last_res: Last residue to analyze (default: last in structure).
            
        Returns:
            ContactResult containing detected interactions and scores.
        """
        # Load structure/trajectory
        if trajectory:
            universe = Universe(topology, trajectory)
        else:
            universe = Universe(topology)
        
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
                universe, first_res, last_res, topology
            )
        else:
            # Multi-frame analysis
            return self._analyze_trajectory(
                universe, first_res, last_res, topology
            )
    
    def _analyze_single_frame(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
        source_file: str,
    ) -> ContactResult:
        """Analyze a single frame/structure."""
        # Get candidate residue pairs
        residue_pairs = self._get_candidate_pairs(universe, first_res, last_res)
        
        # Detect interactions
        all_interactions = []
        for res1, res2 in residue_pairs:
            interactions = self._detect_interactions(res1, res2, universe)
            all_interactions.extend(interactions)
        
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
    ) -> ContactResult:
        """Analyze multiple frames in a trajectory."""
        n_frames = len(universe.trajectory)
        
        # Storage for all frame results
        all_interactions_by_frame: List[List[DetectedInteraction]] = []
        
        for ts in universe.trajectory:
            residue_pairs = self._get_candidate_pairs(universe, first_res, last_res)
            frame_interactions = []
            
            for res1, res2 in residue_pairs:
                interactions = self._detect_interactions(res1, res2, universe)
                frame_interactions.extend(interactions)
            
            all_interactions_by_frame.append(frame_interactions)
        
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
            },
        )
    
    def _get_candidate_pairs(
        self,
        universe: Universe,
        first_res: int,
        last_res: int,
    ) -> List[Tuple[int, int]]:
        """Get candidate residue pairs based on CA distance pre-filtering."""
        # Select CA atoms
        ca_atoms = universe.select_atoms(
            f"name CA and resid {first_res}:{last_res}"
        )
        
        if len(ca_atoms) == 0:
            return []
        
        # Calculate CA-CA distances
        ca_dists = distance_array(ca_atoms.positions, ca_atoms.positions)
        
        # Get residue numbers
        ca_resids = ca_atoms.resids
        
        # Find pairs within distance cutoff and sequence separation
        pairs = []
        n_residues = len(ca_resids)
        
        for i in range(n_residues):
            for j in range(i + 1, n_residues):
                res1, res2 = int(ca_resids[i]), int(ca_resids[j])
                
                # Check sequence separation
                if abs(res2 - res1) < self.min_sequence_separation:
                    continue
                
                # Check CA distance
                if ca_dists[i, j] > self.max_ca_distance:
                    continue
                
                pairs.append((res1, res2))
        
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
