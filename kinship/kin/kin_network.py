"""KIN-specific network analysis for conserved interactions."""

from typing import List, Dict, Optional, Any, Set
import numpy as np
import pandas as pd
from collections import Counter

from kinship.core.interaction_network import InteractionNetwork, Interaction


class KINNetwork(InteractionNetwork):
    """
    Network for analyzing conserved interactions across protein families (KIN).
    
    This class implements the Key Interaction Networks (KIN) approach for 
    identifying evolutionarily conserved non-covalent interaction networks
    across protein families.
    
    Key features:
    - Identify shared interactions across multiple structures
    - Calculate conservation scores for interactions
    - Find missing interactions in specific structures
    - Compare networks across protein families
    """
    
    def __init__(self, name: str = "KINNetwork"):
        """
        Initialize a KINNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
        self.structures: Dict[str, List[Interaction]] = {}
        self.conserved_threshold: float = 0.5  # Fraction of structures needed for conservation
    
    def add_structure(self, structure_id: str, interactions: List[Interaction]) -> None:
        """
        Add interactions from a specific structure.
        
        Args:
            structure_id: Identifier for the structure
            interactions: List of interactions in this structure
        """
        self.structures[structure_id] = interactions
        # Update global interaction list
        self.add_interactions(interactions)
    
    def find_conserved_interactions(self, 
                                   min_conservation: Optional[float] = None) -> List[Interaction]:
        """
        Identify interactions conserved across multiple structures.
        
        Args:
            min_conservation: Minimum fraction of structures (0-1) where 
                            interaction must be present. Defaults to self.conserved_threshold
        
        Returns:
            List of conserved interactions
        """
        if min_conservation is None:
            min_conservation = self.conserved_threshold
        
        if not self.structures:
            return []
        
        # Count occurrences of each interaction across structures
        interaction_counts: Dict[tuple, int] = Counter()
        interaction_examples: Dict[tuple, Interaction] = {}
        
        for structure_id, interactions in self.structures.items():
            seen_in_structure = set()
            for interaction in interactions:
                key = (interaction.residue1, interaction.residue2, interaction.interaction_type)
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
                # Update frequency to reflect conservation
                conserved_interaction = Interaction(
                    residue1=interaction.residue1,
                    residue2=interaction.residue2,
                    interaction_type=interaction.interaction_type,
                    distance=interaction.distance,
                    frequency=count / num_structures,
                    energy=interaction.energy,
                    metadata={**interaction.metadata, 'conservation_count': count}
                )
                conserved.append(conserved_interaction)
        
        return conserved
    
    def find_missing_interactions(self, 
                                 target_structure: str,
                                 min_conservation: Optional[float] = None) -> List[Interaction]:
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
        target_interactions = set(self.structures[target_structure])
        
        missing = []
        for interaction in conserved:
            # Check if this interaction exists in target
            found = False
            for target_int in target_interactions:
                if (target_int.residue1 == interaction.residue1 and
                    target_int.residue2 == interaction.residue2 and
                    target_int.interaction_type == interaction.interaction_type):
                    found = True
                    break
            
            if not found:
                missing.append(interaction)
        
        return missing
    
    def calculate_network_similarity(self, 
                                    structure1: str, 
                                    structure2: str) -> float:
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
        
        interactions1 = set(self.structures[structure1])
        interactions2 = set(self.structures[structure2])
        
        if len(interactions1) == 0 and len(interactions2) == 0:
            return 1.0
        
        intersection = len(interactions1 & interactions2)
        union = len(interactions1 | interactions2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_similarity_matrix(self) -> pd.DataFrame:
        """
        Calculate pairwise similarity matrix for all structures.
        
        Returns:
            DataFrame with similarity values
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
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform KIN analysis on the network.
        
        Returns:
            Dictionary with analysis results including:
            - conserved_interactions: List of conserved interactions
            - num_structures: Number of structures analyzed
            - similarity_matrix: Pairwise structure similarities
        """
        conserved = self.find_conserved_interactions()
        
        results = {
            'num_structures': len(self.structures),
            'total_interactions': len(self.interactions),
            'conserved_interactions': conserved,
            'num_conserved': len(conserved),
            'conservation_threshold': self.conserved_threshold,
        }
        
        if len(self.structures) > 1:
            results['similarity_matrix'] = self.get_similarity_matrix()
        
        return results
    
    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """
        Generate visualization script for the network.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            **kwargs: Additional parameters
        """
        conserved = self.find_conserved_interactions()
        
        if format.lower() == "pymol":
            self._generate_pymol_script(output_path, conserved, **kwargs)
        elif format.lower() == "chimerax":
            self._generate_chimerax_script(output_path, conserved, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _generate_pymol_script(self, 
                               output_path: str, 
                               interactions: List[Interaction],
                               **kwargs) -> None:
        """Generate PyMOL visualization script."""
        with open(output_path, 'w') as f:
            f.write("# PyMOL script for conserved interaction network\n")
            f.write("# Generated by KINSHIP KINNetwork\n\n")
            f.write("from pymol import cmd\n\n")
            
            # Color by conservation
            f.write("# Show conserved interactions\n")
            for i, interaction in enumerate(interactions):
                res1 = interaction.residue1.split('-')
                res2 = interaction.residue2.split('-')
                
                conservation = interaction.frequency
                # Color intensity based on conservation
                color_value = min(255, int(conservation * 255))
                
                f.write(f"# Interaction {i+1}: {interaction.interaction_type} "
                       f"(conservation: {conservation:.2f})\n")
                f.write(f"cmd.distance('interaction_{i+1}', "
                       f"'resi {res1[1]} and chain {res1[2]}', "
                       f"'resi {res2[1]} and chain {res2[2]}')\n")
            
            f.write("\n# Customize display\n")
            f.write("cmd.hide('everything')\n")
            f.write("cmd.show('cartoon')\n")
            f.write("cmd.set('dash_gap', 0)\n")
    
    def _generate_chimerax_script(self, 
                                  output_path: str, 
                                  interactions: List[Interaction],
                                  **kwargs) -> None:
        """Generate ChimeraX visualization script."""
        with open(output_path, 'w') as f:
            f.write("# ChimeraX script for conserved interaction network\n")
            f.write("# Generated by KINSHIP KINNetwork\n\n")
            
            f.write("# Show conserved interactions\n")
            for i, interaction in enumerate(interactions):
                res1 = interaction.residue1.split('-')
                res2 = interaction.residue2.split('-')
                
                conservation = interaction.frequency
                
                f.write(f"# Interaction {i+1}: {interaction.interaction_type} "
                       f"(conservation: {conservation:.2f})\n")
                f.write(f"distance interaction_{i+1} "
                       f":{res1[1]}.{res1[2]} :{res2[1]}.{res2[2]}\n")
            
            f.write("\n# Customize display\n")
            f.write("hide atoms\n")
            f.write("show cartoons\n")
