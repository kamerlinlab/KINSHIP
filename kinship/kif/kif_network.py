"""KIF-specific network analysis for conformational changes."""

from typing import List, Dict, Optional, Any, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from kinship.core.interaction_network import InteractionNetwork, Interaction


class KIFNetwork(InteractionNetwork):
    """
    Network for analyzing interactions associated with conformational changes (KIF).
    
    This class implements the Key Interactions Finder (KIF) approach for 
    identifying molecular interactions that regulate conformational changes.
    
    Key features:
    - Associate interactions with target variables (e.g., RMSD, distances)
    - Perform statistical analysis of interaction importance
    - Support for both continuous (regression) and categorical (classification) targets
    - Calculate per-residue importance scores
    """
    
    def __init__(self, name: str = "KIFNetwork"):
        """
        Initialize a KIFNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
        self.target_values: Optional[np.ndarray] = None
        self.target_type: Optional[str] = None  # 'continuous' or 'categorical'
        self.frame_interactions: List[List[Interaction]] = []  # Interactions per frame
        self.importance_scores: Optional[Dict[str, float]] = None
    
    def add_frame_interactions(self, 
                              frame_interactions: List[Interaction],
                              target_value: Any) -> None:
        """
        Add interactions from a trajectory frame with associated target value.
        
        Args:
            frame_interactions: List of interactions in this frame
            target_value: Target variable value for this frame
        """
        self.frame_interactions.append(frame_interactions)
        
        # Initialize or append target values
        if self.target_values is None:
            self.target_values = np.array([target_value])
        else:
            self.target_values = np.append(self.target_values, target_value)
        
        # Add to global interaction list (calculate frequencies later)
        self.add_interactions(frame_interactions)
    
    def set_target_type(self, target_type: str) -> None:
        """
        Set the type of target variable.
        
        Args:
            target_type: Either 'continuous' or 'categorical'
        """
        if target_type not in ['continuous', 'categorical']:
            raise ValueError("target_type must be 'continuous' or 'categorical'")
        self.target_type = target_type
    
    def calculate_interaction_frequencies(self) -> Dict[tuple, float]:
        """
        Calculate the frequency of each interaction across frames.
        
        Returns:
            Dictionary mapping interaction key to frequency
        """
        if not self.frame_interactions:
            return {}
        
        interaction_counts: Dict[tuple, int] = {}
        total_frames = len(self.frame_interactions)
        
        for frame_ints in self.frame_interactions:
            seen = set()
            for interaction in frame_ints:
                key = (interaction.residue1, interaction.residue2, interaction.interaction_type)
                if key not in seen:
                    interaction_counts[key] = interaction_counts.get(key, 0) + 1
                    seen.add(key)
        
        # Convert to frequencies
        frequencies = {key: count / total_frames 
                      for key, count in interaction_counts.items()}
        
        return frequencies
    
    def calculate_importance_scores(self, method: str = "auto") -> Dict[str, float]:
        """
        Calculate importance scores for each interaction.
        
        Args:
            method: Statistical method ('correlation' for continuous, 
                   'chisquare' for categorical, 'auto' to use target_type)
        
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
        
        # Create binary matrix: frames x interactions
        unique_interactions = list(set(
            (int.residue1, int.residue2, int.interaction_type)
            for frame in self.frame_interactions
            for int in frame
        ))
        
        n_frames = len(self.frame_interactions)
        interaction_matrix = np.zeros((n_frames, len(unique_interactions)))
        
        for frame_idx, frame_ints in enumerate(self.frame_interactions):
            for interaction in frame_ints:
                key = (interaction.residue1, interaction.residue2, interaction.interaction_type)
                if key in unique_interactions:
                    int_idx = unique_interactions.index(key)
                    interaction_matrix[frame_idx, int_idx] = 1
        
        # Calculate scores based on method
        scores = {}
        
        if method == "correlation":
            # Point-biserial correlation for binary feature vs continuous target
            # Ensure target values are numeric
            try:
                target_numeric = np.array(self.target_values, dtype=float)
            except (ValueError, TypeError):
                raise ValueError("Target values must be numeric for correlation method")
            
            for int_idx, int_key in enumerate(unique_interactions):
                interaction_present = interaction_matrix[:, int_idx]
                
                # Calculate correlation
                if np.std(interaction_present) > 0:
                    corr, p_value = stats.pointbiserialr(interaction_present, target_numeric)
                    score = abs(corr)  # Use absolute value
                else:
                    score = 0.0
                
                int_id = f"{int_key[0]}-{int_key[1]}-{int_key[2]}"
                scores[int_id] = score
        
        elif method == "chisquare":
            # Chi-square test for categorical association
            for int_idx, int_key in enumerate(unique_interactions):
                interaction_present = interaction_matrix[:, int_idx]
                
                # Create contingency table
                unique_targets = np.unique(self.target_values)
                try:
                    # Simple chi-square approximation
                    contingency = []
                    for target in unique_targets:
                        target_mask = self.target_values == target
                        present_and_target = np.sum(interaction_present & target_mask)
                        absent_and_target = np.sum(~interaction_present.astype(bool) & target_mask)
                        contingency.append([present_and_target, absent_and_target])
                    
                    chi2, p_value = stats.chi2_contingency(np.array(contingency))[:2]
                    score = chi2  # Use chi-square statistic as score
                except:
                    score = 0.0
                
                int_id = f"{int_key[0]}-{int_key[1]}-{int_key[2]}"
                scores[int_id] = score
        
        self.importance_scores = scores
        return scores
    
    def get_top_interactions(self, n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top N most important interactions.
        
        Args:
            n: Number of top interactions to return
        
        Returns:
            List of (interaction_id, score) tuples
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
            # Parse interaction ID
            parts = int_id.split('-')
            if len(parts) >= 5:  # residue1-residue2-type format
                res1 = '-'.join(parts[:3])  # First residue
                res2 = '-'.join(parts[3:6])  # Second residue
                
                residue_scores[res1] = residue_scores.get(res1, 0.0) + score
                residue_scores[res2] = residue_scores.get(res2, 0.0) + score
        
        return residue_scores
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform KIF analysis on the network.
        
        Returns:
            Dictionary with analysis results including:
            - interaction_importance: Importance scores for interactions
            - residue_importance: Importance scores for residues
            - top_interactions: Top N most important interactions
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        frequencies = self.calculate_interaction_frequencies()
        residue_importance = self.calculate_residue_importance()
        top_interactions = self.get_top_interactions(n=20)
        
        results = {
            'num_frames': len(self.frame_interactions),
            'num_unique_interactions': len(frequencies),
            'target_type': self.target_type,
            'interaction_importance': self.importance_scores,
            'residue_importance': residue_importance,
            'top_interactions': top_interactions,
            'interaction_frequencies': frequencies,
        }
        
        return results
    
    def visualize(self, output_path: str, format: str = "pymol", 
                 top_n: int = 20, **kwargs) -> None:
        """
        Generate visualization script highlighting important interactions.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            top_n: Number of top interactions to visualize
            **kwargs: Additional parameters
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        top_interactions = self.get_top_interactions(n=top_n)
        
        if format.lower() == "pymol":
            self._generate_pymol_script(output_path, top_interactions, **kwargs)
        elif format.lower() == "chimerax":
            self._generate_chimerax_script(output_path, top_interactions, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _generate_pymol_script(self, 
                               output_path: str, 
                               top_interactions: List[Tuple[str, float]],
                               **kwargs) -> None:
        """Generate PyMOL visualization script."""
        with open(output_path, 'w') as f:
            f.write("# PyMOL script for key interactions\n")
            f.write("# Generated by KINSHIP KIFNetwork\n\n")
            f.write("from pymol import cmd\n\n")
            
            # Normalize scores for visualization
            max_score = max(score for _, score in top_interactions) if top_interactions else 1.0
            
            f.write("# Show key interactions\n")
            for i, (int_id, score) in enumerate(top_interactions):
                parts = int_id.split('-')
                if len(parts) >= 6:
                    res1_num = parts[1]
                    res1_chain = parts[2]
                    res2_num = parts[4]
                    res2_chain = parts[5]
                    
                    normalized_score = score / max_score if max_score > 0 else 0
                    
                    f.write(f"# Interaction {i+1}: {int_id} (importance: {score:.3f})\n")
                    f.write(f"cmd.distance('interaction_{i+1}', "
                           f"'resi {res1_num} and chain {res1_chain}', "
                           f"'resi {res2_num} and chain {res2_chain}')\n")
            
            f.write("\n# Customize display\n")
            f.write("cmd.hide('everything')\n")
            f.write("cmd.show('cartoon')\n")
            f.write("cmd.set('dash_gap', 0)\n")
            
            # Color by importance
            residue_importance = self.calculate_residue_importance()
            if residue_importance:
                max_res_score = max(residue_importance.values())
                f.write("\n# Color residues by importance\n")
                for residue, score in residue_importance.items():
                    parts = residue.split('-')
                    if len(parts) >= 3:
                        res_num = parts[1]
                        chain = parts[2]
                        normalized = score / max_res_score if max_res_score > 0 else 0
                        # Use spectrum coloring from white (low) to red (high)
                        f.write(f"cmd.color('red', 'resi {res_num} and chain {chain}')\n")
    
    def _generate_chimerax_script(self, 
                                  output_path: str, 
                                  top_interactions: List[Tuple[str, float]],
                                  **kwargs) -> None:
        """Generate ChimeraX visualization script."""
        with open(output_path, 'w') as f:
            f.write("# ChimeraX script for key interactions\n")
            f.write("# Generated by KINSHIP KIFNetwork\n\n")
            
            f.write("# Show key interactions\n")
            for i, (int_id, score) in enumerate(top_interactions):
                parts = int_id.split('-')
                if len(parts) >= 6:
                    res1_num = parts[1]
                    res1_chain = parts[2]
                    res2_num = parts[4]
                    res2_chain = parts[5]
                    
                    f.write(f"# Interaction {i+1}: {int_id} (importance: {score:.3f})\n")
                    f.write(f"distance interaction_{i+1} "
                           f":{res1_num}.{res1_chain} :{res2_num}.{res2_chain}\n")
            
            f.write("\n# Customize display\n")
            f.write("hide atoms\n")
            f.write("show cartoons\n")
