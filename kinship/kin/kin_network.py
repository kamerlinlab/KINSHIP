"""KIN-specific network analysis for conserved interactions."""

from typing import List, Dict, Optional, Any, Set
import numpy as np
import pandas as pd
from collections import Counter

from kinship.core.kinship_network import KINSHIPNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.contacts.contact_result import ContactResult
from kinship.scoring import KIN_PRESET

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
        self.scoring_preset = KIN_PRESET
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.conserved_threshold: float = 0.5  # Fraction needed for conservation

    def _contact_analysis_defaults(self) -> Dict[str, Any]:
        return {"include_waters": False, "fast": True}

    @property
    def contact_results(self) -> Dict[str, ContactResult]:
        """Compatibility alias for the canonical result mapping."""
        return self.results

    @property
    def structures(self) -> Dict[str, List[Interaction]]:
        """Derived per-structure interaction view."""
        return {
            source_id: list(result.interactions)
            for source_id, result in self.results.items()
        }
    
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
            result = ContactResult(
                interactions=list(interactions),
                source_file=topology or structure_id,
                metadata={"source_id": structure_id},
            )
        elif topology is not None:
            options = {"include_waters": False, **analyze_kwargs}
            result = self.contact_analyzer.analyze(topology, trajectory, **options)
        else:
            raise ValueError("Provide interactions or topology")
        self.add_result(structure_id, result, replace=structure_id in self.results)
 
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
        
        result = self.analyze_conservation("identity")
        conserved = []
        for record in result.conserved(min_conservation):
            interaction = record.representative
            conserved.append(Interaction(
                endpoint1=interaction.endpoint1,
                endpoint2=interaction.endpoint2,
                interaction_type=interaction.interaction_type,
                distance=interaction.distance,
                occupancy=record.score,
                metadata={**interaction.metadata, "structures": record.structures},
            ))
        return conserved

    def analyze_conservation(self, strategy="identity", **options):
        """Run an explicit conservation method over this network's results."""
        from kinship.analysis.conservation import (
            IdentityConservation,
            SequenceConservation,
            SpatialSiteConservation,
            StructuralConservation,
        )

        if hasattr(strategy, "analyze"):
            engine = strategy
        else:
            engines = {
                "identity": IdentityConservation,
                "sequence": SequenceConservation,
                "structural": StructuralConservation,
                "spatial": SpatialSiteConservation,
                "spatial_site": SpatialSiteConservation,
            }
            if strategy not in engines:
                raise ValueError(f"Unknown conservation strategy: {strategy}")
            engine = engines[strategy](**options)
        return engine.analyze(self.results)
    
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
        target_keys = {i.key for i in self.structures[target_structure]}
        
        missing = []
        for interaction in conserved:
            if interaction.key not in target_keys:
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
        
        keys1 = {i.key for i in self.structures[structure1]}
        keys2 = {i.key for i in self.structures[structure2]}
        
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
        conserved = self.find_conserved_interactions(min_conservation)
        if format.lower() == "pymol":
            from kinship.visualization.pymol_export import write_dual_pymol
            write_dual_pymol(
                output_path,
                interactions=conserved,
                scores={interaction.key: interaction.occupancy for interaction in conserved},
                min_score=min_conservation or 0.0,
                score_name="kin_conservation",
            )
            return
        super().visualize(output_path, format=format, **kwargs)
    
    def __repr__(self) -> str:
        """String representation of the network."""
        return (f"KINNetwork(name='{self.name}', "
                f"structures={len(self.structures)}, "
                f"interactions={len(self.interactions)})")
