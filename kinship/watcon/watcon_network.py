"""WatCon-specific network analysis for water/ion/solvent interactions"""

from typing import List, Dict, Optional, Any, Set
import numpy as np
import pandas as pd
from collections import Counter

from kinship.core.kinship_network import KINSHIPNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer, ContactResult


class WatConNetwork(KINSHIPNetwork):
    """
    Network for analyzing water-mediated interactions across trajectories and protein families.

    This class extends KINSHIPNetwork with ideas originally introduced with the WatCon 
    tool.

    Key features:
    - Water conservation analysis across structures
    - Calculate interaction scores involving water molecules
    - Compare water networks across protein structures
    - Modified scoring and network comparison from KINSHIP networks to more 
      effectively account for water

    Inherits from KINSHIPNetwork:
    - Visualization (PyMOL, ChimeraX)
    

    Example:
        >>> watcon = WatConNetwork("ptps")
        ... (add things here)
    """

    def __init__(self, name: str = "WatConNetwork", contact_analyzer_config: Dict=None):
        """
        Initialize a WatConNetwork

        Args:
            name: Name identifier for this network
        """

        super().__init__(name)
        self.structures: Dict[str, List[Interaction]] = {}
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.conserved_threshold: float = 0.5 # Fraction needed for conservation
        self.contact_results: Dict[str, ContactResult] = {}

    def add_structure(self, structure_id: str, 
                      interactions: List[Interaction]=None, 
                      topology: str=None,
                      trajectory: Optional[str] = None,
                      **analyze_kwargs) -> None:
        """
        Add interactions from a specific structure either by providing interactions directly or by analyzing a structure with ContactAnalyzer.  
        
        Args:
            structure_id: Identifier for the structure (e.g., PDB ID)
            interactions: List of interactions in this structure
            topology: Topology file for analysis
            trajectory: Trajectory file for analysis (optional)
            **analyze_kwargs: Additional arguments for ContactAnalyzer.analyze()
        """
        if interactions is not None:
            self.structures[structure_id] = interactions
        elif topology is not None:
            result = self.contact_analyzer.analyze(topology, trajectory, include_waters=True, **analyze_kwargs)
            interactions = result.interactions
            self.structures[structure_id] = interactions

        # Update global interaction list
        self.add_interactions(interactions)

    def find_conserved_interactions(self, min_conservation: Optional[float] = None) -> List[Interaction]:
        """
        Identify interactions conserved across multiple structures, ambivalent to water names (uses clustered positions)
        """

        if min_conservation is None:
            min_conservation = self.conserved_threshold

        if not self.structures:
            return []
        
        interaction_counts: Dict[tuple, int] = Counter()
        interaction_examples: Dict[tuple, Interaction] = {}

        #KIN way of doing this, needs to be changed for ambiguous water
        for structure_id, interactions in self.structures.items():
            seen_in_structure: Set[tuple] = set()
            for interaction in interactions:
                key = interaction.to_key()
                if key not in seen_in_structure:
                    interaction_counts[key] += 1
                    interaction_examples[key] = interaction
                    seen_in_structure.add(key)

    def find_conserved_water_sites(self, min_conservation: Optional[float] = None):

        if min_conservation is None:
            min_conservation = self.conserved_threshold
        return None
        
    def analyze(self) -> Dict[str, Any]:
        """
        Perform WatCon analysis on the network

        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - (...) etc
        """
        results = super().analyze()

        #... (add analyses)

        results.update({
            'ADD HERE'
        })

        return results
    
    def visualize(self) -> None:
        pass

    