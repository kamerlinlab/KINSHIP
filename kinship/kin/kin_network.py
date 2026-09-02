"""KIN-specific network analysis for conserved interactions."""

from typing import List, Dict, Optional, Any, Set
import numpy as np
import pandas as pd
from collections import Counter

from kinship.core.kinship_network import KINSHIPNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer, ContactResult

class KINNetwork(KINSHIPNetwork):
    """
    Network for analyzing conserved interactions across protein families (KIN).
    
    This class extends KINSHIPNetwork with the Key Interaction Networks (KIN) 
    approach for identifying evolutionarily conserved non-covalent interaction 
    networks across protein families.
    
    Key features:
    - Identify shared interactions across multiple structures
    - Calculate conservation scores for interactions
    - Find missing interactions in specific structures
    - Compare networks across protein families
    
    Inherits from KINSHIPNetwork:
    - Visualization (PyMOL, ChimeraX)
    - Network comparison and merging
    - Scoring capabilities
    
    Example:
        >>> kin = KINNetwork("beta_lactamases")
        >>> kin.add_structure("TEM-1", tem1_interactions)
        >>> kin.add_structure("CTX-M", ctxm_interactions)
        >>> conserved = kin.find_conserved_interactions(min_conservation=0.8)
    """
    
    def __init__(self, name: str = "KINNetwork", 
                 contact_analyzer_config: Dict=None):
        """
        Initialize a KINNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.structures: Dict[str, List[Interaction]] = {}
        self.conserved_threshold: float = 0.5  # Fraction needed for conservation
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
            result = self.contact_analyzer.analyze(topology, trajectory, include_waters=False, **analyze_kwargs)
            interactions = result.interactions
            self.structures[structure_id] = interactions

        # Update global interaction list
        self.add_interactions(interactions)
 
    def find_conserved_interactions(
        self, 
        min_conservation: Optional[float] = None
    ) -> List[Interaction]:
        """
        Identify interactions conserved across multiple structures.
        
        Args:
            min_conservation: Minimum fraction of structures (0-1) where 
                            interaction must be present. Defaults to conserved_threshold
        
        Returns:
            List of conserved interactions with occupancy set to conservation level
        """
        if min_conservation is None:
            min_conservation = self.conserved_threshold
        
        if not self.structures:
            return []
        
        # Count occurrences of each interaction across structures
        interaction_counts: Dict[tuple, int] = Counter()
        interaction_examples: Dict[tuple, Interaction] = {}
        
        for structure_id, interactions in self.structures.items():
            seen_in_structure: Set[tuple] = set()
            for interaction in interactions:
                key = interaction.to_key()
                if key not in seen_in_structure:
                    interaction_counts[key] += 1
                    interaction_examples[key] = interaction
                    seen_in_structure.add(key)
        
        # Find conserved interactions
        num_structures = len(self.structures)
        min_count = int(np.ceil(min_conservation * num_structures))
        
        conserved = []
        for key, count in interaction_counts.items():
            if count >= min_count:
                interaction = interaction_examples[key]
                # Update occupancy to reflect conservation
                conserved_interaction = Interaction(
                    res1_name=interaction.res1_name,
                    res1_num=interaction.res1_num,
                    res2_name=interaction.res2_name,
                    res2_num=interaction.res2_num,
                    interaction_type=interaction.interaction_type,
                    res1_part=interaction.res1_part,
                    res2_part=interaction.res2_part,
                    distance=interaction.distance,
                    occupancy=count / num_structures,
                    chain1=interaction.chain1,
                    chain2=interaction.chain2,
                    metadata={**interaction.metadata, 'conservation_count': count}
                )
                conserved.append(conserved_interaction)
        
        return conserved
    
    def find_missing_interactions(
        self, 
        target_structure: str,
        min_conservation: Optional[float] = None
    ) -> List[Interaction]:
        """
        Find conserved interactions missing in a target structure.
        
        Args:
            target_structure: Structure ID to check for missing interactions
            min_conservation: Minimum conservation threshold
        
        Returns:
            List of missing conserved interactions
        """
        if target_structure not in self.structures:
            raise ValueError(f"Structure {target_structure} not found in network")
        
        conserved = self.find_conserved_interactions(min_conservation)
        target_keys = {i.to_key() for i in self.structures[target_structure]}
        
        missing = []
        for interaction in conserved:
            if interaction.to_key() not in target_keys:
                missing.append(interaction)
        
        return missing
    
    def calculate_network_similarity(
        self, 
        structure1: str, 
        structure2: str
    ) -> float:
        """
        Calculate similarity between two structures based on shared interactions.
        
        Args:
            structure1: First structure ID
            structure2: Second structure ID
        
        Returns:
            Jaccard similarity coefficient (0-1)
        """
        if structure1 not in self.structures or structure2 not in self.structures:
            raise ValueError("One or both structures not found")
        
        keys1 = {i.to_key() for i in self.structures[structure1]}
        keys2 = {i.to_key() for i in self.structures[structure2]}
        
        if len(keys1) == 0 and len(keys2) == 0:
            return 1.0
        
        intersection = len(keys1 & keys2)
        union = len(keys1 | keys2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_similarity_matrix(self) -> pd.DataFrame:
        """
        Calculate pairwise similarity matrix for all structures.
        
        Returns:
            DataFrame with Jaccard similarity values
        """
        structure_ids = list(self.structures.keys())
        n = len(structure_ids)
        
        similarity_matrix = np.zeros((n, n))
        
        for i, struct1 in enumerate(structure_ids):
            for j, struct2 in enumerate(structure_ids):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                elif i < j:
                    sim = self.calculate_network_similarity(struct1, struct2)
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim
        
        return pd.DataFrame(
            similarity_matrix, 
            index=structure_ids, 
            columns=structure_ids
        )
    
    def get_structure_ids(self) -> List[str]:
        """
        Get list of structure IDs in the network.
        
        Returns:
            List of structure identifiers
        """
        return list(self.structures.keys())
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform KIN conservation analysis on the network.
        
        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - conserved_interactions: List of conserved interactions
            - num_structures: Number of structures analyzed
            - similarity_matrix: Pairwise structure similarities
        """
        # Get base analysis
        results = super().analyze()
        
        # Add KIN-specific analysis
        conserved = self.find_conserved_interactions()
        
        results.update({
            'num_structures': len(self.structures),
            'conserved_interactions': conserved,
            'num_conserved': len(conserved),
            'conservation_threshold': self.conserved_threshold,
        })
        
        if len(self.structures) > 1:
            results['similarity_matrix'] = self.get_similarity_matrix()
        
        return results
    
    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """
        Generate visualization script highlighting conserved interactions.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            **kwargs: Additional parameters:
                - min_conservation: Minimum conservation threshold
                - color_by_conservation: Color by conservation level (default True)
        """
        min_conservation = kwargs.pop('min_conservation', None)
        color_by_conservation = kwargs.pop('color_by_conservation', True)
        
        # Get conserved interactions
        conserved = self.find_conserved_interactions(min_conservation)
        
        # Temporarily set interactions to conserved set for visualization
        original_interactions = self.interactions
        self.interactions = conserved
        
        try:
            super().visualize(output_path, format=format, **kwargs)
        finally:
            self.interactions = original_interactions
    
    def __repr__(self) -> str:
        """String representation of the network."""
        return (f"KINNetwork(name='{self.name}', "
                f"structures={len(self.structures)}, "
                f"interactions={len(self.interactions)})")
