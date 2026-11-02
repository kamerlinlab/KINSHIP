"""Extended network class with scoring and visualization capabilities."""

from typing import List, Dict, Optional, Any, Tuple, Union, Callable
import numpy as np
import pandas as pd

from kinship.core.interaction_network import InteractionNetwork, Interaction


class KINSHIPNetwork(InteractionNetwork):
    """
    Extended network class with scoring and visualization capabilities.
    
    This class extends InteractionNetwork with:
    - Score tracking for interactions (continuous or binary)
    - Visualization output (PyMOL, ChimeraX)
    - Network comparison and merging operations
    
    KINSHIPNetwork serves as the base for specialized analysis:
    - KINNetwork: Conservation analysis across structures
    - KIFNetwork: Importance analysis across trajectory frames
    - WatConNetwork: Water/Solvent analysis across structures
    
    Attributes:
        name (str): Name of the network
        interactions (List[Interaction]): List of interactions
        scores (pd.DataFrame): Per-frame/structure scores for interactions
        scoring_type (str): Type of scoring ('binary' or 'continuous')
    
    Example:
        >>> network = KINSHIPNetwork("analysis")
        >>> network.add_interaction(interaction)
        >>> network.visualize("output.py", format="pymol")
    """
    
    def __init__(self, name: str = "KINSHIPNetwork"):
        """
        Initialize a KINSHIPNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
        self.scoring_type: str = "binary"  # 'binary' or 'continuous'
    
    def set_scores(self, scores: pd.DataFrame, scoring_type: str = "binary") -> None:
        """
        Set interaction scores from a DataFrame.
        
        Args:
            scores: DataFrame with interaction scores (rows=frames, cols=interactions)
            scoring_type: Type of scoring ('binary' or 'continuous')
        """
        #THIS IS NOT A GOOD FIX
        if hasattr(scoring_type, 'name'):
            scoring_type = scoring_type.name 
        if scoring_type == 'sigmoid':
            scoring_type = 'continuous'
        if scoring_type not in ['binary', 'continuous']:
            raise ValueError(f"scoring_type must be 'binary' or 'continuous', detected {scoring_type}")
        self.scoring_type = scoring_type
        if not self.results:
            raise ValueError("Attach a ContactResult before setting scores")
        result = next(reversed(self.results.values()))
        if len(scores.columns) != len(result.interactions):
            raise ValueError("Score columns must map one-to-one to interactions")
        result.scores = scores
        result.scoring_type = scoring_type
        result.score_channels[scoring_type] = scores
        result.validate()
    
    def get_occupancies(self) -> Dict[str, float]:
        """
        Calculate occupancy (fraction of frames) for each interaction.
        
        For binary scoring: fraction of frames where interaction is present.
        For sigmoid scoring: fraction of frames where score > 0.
        For continuous scoring: returns mean score values.
        
        Returns:
            Dictionary mapping interaction labels to occupancies/scores.
        """
        if not self.results:
            return {i.to_string(): 1.0 for i in self.interactions}

        occupancies: Dict[str, float] = {}
        for result in self.results.values():
            occupancies.update(result.get_occupancies())
        return occupancies
    
    def compare_to(self, other: 'KINSHIPNetwork') -> Dict[str, Any]:
        """
        Compare this network to another network.
        
        Args:
            other: Another KINSHIPNetwork to compare
        
        Returns:
            Dictionary with comparison results:
            - shared: Interactions in both networks
            - unique_self: Interactions only in this network
            - unique_other: Interactions only in the other network
            - jaccard: Jaccard similarity coefficient
        """
        self_keys = {i.key for i in self.interactions}
        other_keys = {i.key for i in other.interactions}
        
        shared = self_keys & other_keys
        unique_self = self_keys - other_keys
        unique_other = other_keys - self_keys
        
        union = len(self_keys | other_keys)
        jaccard = len(shared) / union if union > 0 else 0.0
        
        return {
            'shared': list(shared),
            'unique_self': list(unique_self),
            'unique_other': list(unique_other),
            'n_shared': len(shared),
            'n_unique_self': len(unique_self),
            'n_unique_other': len(unique_other),
            'jaccard': jaccard,
        }
    
    def merge_with(self, other: 'KINSHIPNetwork', name: Optional[str] = None) -> 'KINSHIPNetwork':
        """
        Merge this network with another, combining unique interactions.
        
        Args:
            other: Another network to merge with
            name: Name for the merged network
        
        Returns:
            New KINSHIPNetwork containing interactions from both
        """
        merged_name = name or f"{self.name}+{other.name}"
        merged = self.__class__(name=merged_name)
        
        # Add interactions from both, avoiding duplicates
        seen_keys = set()
        for interaction in self.interactions:
            key = interaction.key
            if key not in seen_keys:
                merged.add_interaction(interaction)
                seen_keys.add(key)
        
        for interaction in other.interactions:
            key = interaction.key
            if key not in seen_keys:
                merged.add_interaction(interaction)
                seen_keys.add(key)
        
        return merged
    
    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """
        Generate visualization script for the network.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            **kwargs: Additional parameters:
                - color_by: 'type', 'frequency', or 'score'
                - min_frequency: Minimum frequency threshold
                - water_aware: If True, use water-specific atom selection (O for water, CA for protein)
                - color_by_conservation: Color edges by conservation score (water networks)
                - color_by_importance: Color edges by importance score (trajectory analysis)
                - ligand_color_by: 'elst', 'exch', 'ind', 'disp', or 'total' to
                  color ligand dashes by that SAPT0 energy (red attractive,
                  blue repulsive); 'type' (default) keeps type colors
        """
        if format.lower() == "pymol":
            from kinship.visualization.pymol_export import write_dual_pymol

            scores = kwargs.pop("scores", None)
            if scores is None:
                scores = getattr(self, "importance_scores", None)
            using_importance = scores is not None and scores is getattr(
                self, "importance_scores", None
            )
            write_dual_pymol(
                output_path,
                interactions=self.interactions,
                scores=scores,
                min_score=kwargs.get("min_frequency", 0.0),
                color_by_type=kwargs.get("color_by", "type") == "type",
                score_name=kwargs.pop(
                    "score_name",
                    "kif_importance" if using_importance else "occupancy",
                ),
                ligand_color_by=kwargs.get("ligand_color_by", "type"),
            )
        elif format.lower() == "chimerax":
            self._generate_chimerax_script(output_path, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'pymol' or 'chimerax'")
    
    def _generate_pymol_script(self, output_path: str, **kwargs) -> None:
        """Generate PyMOL output through the shared entity-aware projector."""
        from kinship.visualization.pymol_export import export_interactions_to_pymol

        scores = kwargs.pop("scores", None)
        if scores is None:
            scores = getattr(self, "importance_scores", None)
        export_interactions_to_pymol(
            self.interactions,
            output_path,
            scores=scores,
            min_score=kwargs.get("min_frequency", 0.0),
            color_by_type=kwargs.get("color_by", "type") == "type",
        )
    
    def _generate_chimerax_script(self, output_path: str, **kwargs) -> None:
        """Generate ChimeraX visualization script."""
        min_frequency = kwargs.get('min_frequency', 0.0)
        
        interactions = self.get_interactions(min_frequency=min_frequency)
        
        with open(output_path, 'w') as f:
            f.write("# ChimeraX script for interaction network\n")
            f.write(f"# Generated by KINSHIP {self.__class__.__name__}\n")
            f.write(f"# Network: {self.name}\n\n")
            
            f.write("# Show interactions\n")
            for i, interaction in enumerate(interactions):
                  f.write(f"# {interaction.interaction_type} ({interaction.occupancy:.2f})\n")
                  f.write(f"distance int_{i+1} "
                      f":{interaction.endpoint1.number}.{interaction.endpoint1.chain}@CA :{interaction.endpoint2.number}.{interaction.endpoint2.chain}@CA\n")
            
            f.write("\n# Display settings\n")
            f.write("hide atoms\n")
            f.write("show cartoons\n")
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform analysis on the network.
        
        Returns:
            Dictionary with analysis results including base stats
            and occupancies if scores are available.
        """
        # Get base analysis from parent
        results = super().analyze()
        
        # Add occupancy data if available
        if self.scores is not None:
            results['scoring_type'] = self.scoring_type
            results['n_frames'] = len(self.scores)
            results['occupancies'] = self.get_occupancies()
        
        return results
    
    def __repr__(self) -> str:
        """String representation of the network."""
        score_info = ""
        if self.scores is not None:
            score_info = f", frames={len(self.scores)}"
        return (f"{self.__class__.__name__}(name='{self.name}', "
                f"interactions={len(self.interactions)}{score_info})")
