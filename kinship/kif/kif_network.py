"""KIF-specific network analysis for conformational changes."""

from typing import List, Dict, Optional, Any, Tuple, Set, TYPE_CHECKING
import numpy as np
import pandas as pd
from scipy import stats

from kinship.core.kinship_network import KINSHIPNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer, ContactResult

if TYPE_CHECKING:
    from kinship.analysis.regression import RegressionAnalyzer

class KIFNetwork(KINSHIPNetwork):
    """
    Network for analyzing interactions associated with conformational changes (KIF).
    
    This class extends KINSHIPNetwork with the Key Interactions Finder (KIF) 
    approach for identifying molecular interactions that regulate conformational
    changes during MD simulations.
    
    Key features:
    - Associate interactions with target variables (e.g., RMSD, distances)
    - Perform statistical analysis of interaction importance
    - Support for continuous (regression) and categorical (classification) targets
    - Calculate per-residue importance scores
    
    Inherits from KINSHIPNetwork:
    - Visualization (PyMOL, ChimeraX)
    - Network comparison and merging
    - Scoring capabilities
    
    Example:
        >>> kif = KIFNetwork("conformational_analysis")
        >>> kif.set_target_type("continuous")
        >>> for frame_interactions, rmsd in zip(trajectory_contacts, rmsd_values):
        ...     kif.add_frame_interactions(frame_interactions, rmsd)
        >>> importance = kif.calculate_importance_scores()
    """
    
    def __init__(self, name: str = "KIFNetwork", contact_analyzer_config: Dict=None):
        """
        Initialize a KIFNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
        self.target_values: Optional[np.ndarray] = None
        self.target_type: Optional[str] = None  # 'continuous' or 'categorical'
        self.frame_interactions: List[List[Interaction]] = []
        self.importance_scores: Optional[Dict[str, float]] = None
        self.contact_analyzer = ContactAnalyzer(**contact_analyzer_config or {})
        self.contact_result: Optional[ContactResult] = None
        self.regression_analyzer: Optional['RegressionAnalyzer'] = None
        self.importance_scores: Optional[Dict[str, float]] = None
    
    def add_trajectory(self, topology: str, trajectory: str,
                       target_values: np.ndarray, target_type: str = "continuous",
                       **analyze_kwargs) -> None:
        """
        Add interactions directly from a trajectory with associated target variable values."""

        self.contact_result = self.contact_analyzer.analyze(
            topology, trajectory, include_waters=False, **analyze_kwargs)
        self.target_values = target_values
        self.target_type = target_type
        self.add_interactions(self.contact_result.interactions )
        

    def add_frame_interactions(
        self, 
        frame_interactions: List[Interaction],
        target_value: Any
    ) -> None:
        """
        Add interactions from a trajectory frame with associated target value.
        
        Args:
            frame_interactions: List of interactions in this frame
            target_value: Target variable value for this frame (e.g., RMSD, state label)
        """
        self.frame_interactions.append(frame_interactions)
        
        # Initialize or append target values
        if self.target_values is None:
            self.target_values = np.array([target_value])
        else:
            self.target_values = np.append(self.target_values, target_value)
        
        # Add to global interaction list
        self.add_interactions(frame_interactions)
        
        # Invalidate cached scores
        self.importance_scores = None
    
    def set_target_type(self, target_type: str) -> None:
        """
        Set the type of target variable.
        
        Args:
            target_type: Either 'continuous' (for regression) or 
                        'categorical' (for classification)
        """
        if target_type not in ['continuous', 'categorical']:
            raise ValueError("target_type must be 'continuous' or 'categorical'")
        self.target_type = target_type
    
    def calculate_interaction_frequencies(self) -> Dict[Tuple[str, str, str], float]:
        """
        Calculate the frequency of each interaction across frames.
        
        Returns:
            Dictionary mapping interaction key tuple to frequency (0-1)
        """
        if not self.frame_interactions:
            return {}
        
        interaction_counts: Dict[Tuple[str, str, str], int] = {}
        total_frames = len(self.frame_interactions)
        
        for frame_ints in self.frame_interactions:
            seen: Set[Tuple[str, str, str]] = set()
            for interaction in frame_ints:
                key = interaction.to_key()
                if key not in seen:
                    interaction_counts[key] = interaction_counts.get(key, 0) + 1
                    seen.add(key)
        
        # Convert to frequencies
        frequencies = {key: count / total_frames 
                      for key, count in interaction_counts.items()}
        
        return frequencies
    
    def _build_interaction_matrix(self) -> Tuple[np.ndarray, List[Tuple[str, str, str]]]:
        """
        Build binary interaction matrix (frames x interactions).
        
        Returns:
            Tuple of (interaction_matrix, unique_interaction_keys)
        """
        unique_interactions = list(set(
            interaction.to_key()
            for frame in self.frame_interactions
            for interaction in frame
        ))
        
        n_frames = len(self.frame_interactions)
        interaction_matrix = np.zeros((n_frames, len(unique_interactions)))
        
        for frame_idx, frame_ints in enumerate(self.frame_interactions):
            for interaction in frame_ints:
                key = interaction.to_key()
                if key in unique_interactions:
                    int_idx = unique_interactions.index(key)
                    interaction_matrix[frame_idx, int_idx] = 1
        
        return interaction_matrix, unique_interactions
    
    def calculate_importance_scores(self, method: str = "auto") -> Dict[str, float]:
        """
        Calculate importance scores for each interaction.
        
        Args:
            method: Statistical method:
                - 'auto': Use correlation for continuous, chi-square for categorical
                - 'correlation': Point-biserial correlation (continuous targets)
                - 'chisquare': Chi-square test (categorical targets)
                - 'mutual_info': Mutual information
        
        Returns:
            Dictionary mapping interaction identifier to importance score
        """
        if self.target_values is None or len(self.frame_interactions) == 0:
            raise ValueError("No frame data available for analysis")
        
        # Auto-detect method based on target type
        if method == "auto":
            if self.target_type == "categorical":
                method = "chisquare"
            else:
                method = "correlation"
        
        interaction_matrix, unique_interactions = self._build_interaction_matrix()
        
        scores: Dict[str, float] = {}
        
        if method == "correlation":
            scores = self._calculate_correlation_scores(
                interaction_matrix, unique_interactions
            )
        elif method == "chisquare":
            scores = self._calculate_chisquare_scores(
                interaction_matrix, unique_interactions
            )
        elif method == "mutual_info":
            scores = self._calculate_mutual_info_scores(
                interaction_matrix, unique_interactions
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.importance_scores = scores
        return scores
    
    def _calculate_correlation_scores(
        self,
        interaction_matrix: np.ndarray,
        unique_interactions: List[Tuple[str, str, str]]
    ) -> Dict[str, float]:
        """Calculate point-biserial correlation scores."""
        scores: Dict[str, float] = {}
        
        try:
            target_numeric = np.array(self.target_values, dtype=float)
        except (ValueError, TypeError):
            raise ValueError("Target values must be numeric for correlation method")
        
        for int_idx, int_key in enumerate(unique_interactions):
            interaction_present = interaction_matrix[:, int_idx]
            
            if np.std(interaction_present) > 0:
                corr, _ = stats.pointbiserialr(interaction_present, target_numeric)
                score = abs(corr)
            else:
                score = 0.0
            
            int_id = f"{int_key[0]}-{int_key[1]}-{int_key[2]}"
            scores[int_id] = score
        
        return scores
    
    def _calculate_chisquare_scores(
        self,
        interaction_matrix: np.ndarray,
        unique_interactions: List[Tuple[str, str, str]]
    ) -> Dict[str, float]:
        """Calculate chi-square scores for categorical targets."""
        scores: Dict[str, float] = {}
        
        unique_targets = np.unique(self.target_values)
        
        for int_idx, int_key in enumerate(unique_interactions):
            interaction_present = interaction_matrix[:, int_idx]
            
            try:
                contingency = []
                for target in unique_targets:
                    target_mask = self.target_values == target
                    present_and_target = np.sum(
                        interaction_present.astype(bool) & target_mask
                    )
                    absent_and_target = np.sum(
                        ~interaction_present.astype(bool) & target_mask
                    )
                    contingency.append([present_and_target, absent_and_target])
                
                chi2, _ = stats.chi2_contingency(np.array(contingency))[:2]
                score = float(chi2)
            except Exception:
                score = 0.0
            
            int_id = f"{int_key[0]}-{int_key[1]}-{int_key[2]}"
            scores[int_id] = score
        
        return scores
    
    def _calculate_mutual_info_scores(
        self,
        interaction_matrix: np.ndarray,
        unique_interactions: List[Tuple[str, str, str]]
    ) -> Dict[str, float]:
        """Calculate mutual information scores."""
        from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
        
        scores: Dict[str, float] = {}
        
        if self.target_type == "categorical":
            mi_scores = mutual_info_classif(interaction_matrix, self.target_values)
        else:
            mi_scores = mutual_info_regression(interaction_matrix, self.target_values)
        
        for int_idx, int_key in enumerate(unique_interactions):
            int_id = f"{int_key[0]}-{int_key[1]}-{int_key[2]}"
            scores[int_id] = float(mi_scores[int_idx])
        
        return scores
    
    def get_top_interactions(self, n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top N most important interactions.
        
        Args:
            n: Number of top interactions to return
        
        Returns:
            List of (interaction_id, score) tuples, sorted by importance
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        sorted_interactions = sorted(
            self.importance_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_interactions[:n]
    
    def calculate_residue_importance(self) -> Dict[str, float]:
        """
        Calculate per-residue importance by summing interaction scores.
        
        Returns:
            Dictionary mapping residue identifier to importance score
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        residue_scores: Dict[str, float] = {}
        
        for int_id, score in self.importance_scores.items():
            parts = int_id.split('-')
            if len(parts) >= 6:
                res1 = '-'.join(parts[:3])
                res2 = '-'.join(parts[3:6])
                
                residue_scores[res1] = residue_scores.get(res1, 0.0) + score
                residue_scores[res2] = residue_scores.get(res2, 0.0) + score
        
        return residue_scores
    
    def get_n_frames(self) -> int:
        """Get number of trajectory frames."""
        return len(self.frame_interactions)
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform KIF importance analysis on the network.
        
        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - interaction_importance: Importance scores for interactions
            - residue_importance: Importance scores for residues
            - top_interactions: Top N most important interactions
        """
        # Get base analysis
        results = super().analyze()
        
        # Calculate importance if we have frame data
        if self.frame_interactions and self.target_values is not None:
            if self.importance_scores is None:
                self.calculate_importance_scores()
            
            frequencies = self.calculate_interaction_frequencies()
            residue_importance = self.calculate_residue_importance()
            top_interactions = self.get_top_interactions(n=20)
            
            results.update({
                'num_frames': len(self.frame_interactions),
                'num_unique_interactions': len(frequencies),
                'target_type': self.target_type,
                'interaction_importance': self.importance_scores,
                'residue_importance': residue_importance,
                'top_interactions': top_interactions,
                'interaction_frequencies': frequencies,
            })
        
        return results
    
    def visualize(
        self, 
        output_path: str, 
        format: str = "pymol",
        top_n: int = 20, 
        **kwargs
    ) -> None:
        """
        Generate visualization script highlighting important interactions.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            top_n: Number of top interactions to visualize
            **kwargs: Additional visualization parameters
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        # Get top interactions as Interaction objects
        top_ids = {int_id for int_id, _ in self.get_top_interactions(n=top_n)}
        
        # Filter interactions to top ones
        top_interactions = []
        for interaction in self.interactions:
            int_id = f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}-{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}-{interaction.interaction_type.to_string()}"
            if int_id in top_ids:
                # Update occupancy with importance score
                importance = self.importance_scores.get(int_id, 0.0)
                top_interaction = Interaction(
                    res1_name=interaction.res1_name,
                    res1_num=interaction.res1_num,
                    res2_name=interaction.res2_name,
                    res2_num=interaction.res2_num,
                    interaction_type=interaction.interaction_type,
                    res1_part=interaction.res1_part,
                    res2_part=interaction.res2_part,
                    distance=interaction.distance,
                    occupancy=importance,
                    chain1=interaction.chain1,
                    chain2=interaction.chain2,
                    metadata={**interaction.metadata, 'importance': importance}
                )
                top_interactions.append(top_interaction)
        
        # Temporarily set interactions to top set
        original_interactions = self.interactions
        self.interactions = top_interactions
        
        try:
            super().visualize(output_path, format=format, **kwargs)
        finally:
            self.interactions = original_interactions
    
    def __repr__(self) -> str:
        """String representation of the network."""
        return (f"KIFNetwork(name='{self.name}', "
                f"frames={len(self.frame_interactions)}, "
                f"interactions={len(self.interactions)})")
