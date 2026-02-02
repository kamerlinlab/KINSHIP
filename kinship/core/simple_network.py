"""Simple concrete implementation of InteractionNetwork."""

from typing import Dict, Any, Optional
from kinship.core.interaction_network import InteractionNetwork


class SimpleInteractionNetwork(InteractionNetwork):
    """
    A simple concrete implementation of InteractionNetwork.
    
    This class provides a basic network that can be used for:
    - Storing and querying interactions
    - Converting to DataFrames for analysis
    - Basic filtering and statistics
    
    For more specialized analysis, use KINNetwork (conservation analysis)
    or KIFNetwork (conformational change analysis).
    """
    
    def __init__(self, name: str = "SimpleNetwork"):
        """
        Initialize a SimpleInteractionNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform basic analysis on the interaction network.
        
        Returns:
            Dictionary containing:
            - n_interactions: Total number of interactions
            - n_residues: Number of unique residues
            - interaction_types: Count per interaction type
            - mean_frequency: Average interaction frequency
            - connectivity: Average connections per residue
        """
        if not self.interactions:
            return {
                'n_interactions': 0,
                'n_residues': 0,
                'interaction_types': {},
                'mean_frequency': 0.0,
                'connectivity': 0.0,
            }
        
        # Count interaction types
        type_counts = {}
        for interaction in self.interactions:
            t = interaction.interaction_type
            type_counts[t] = type_counts.get(t, 0) + 1
        
        # Calculate connectivity
        residues = self.get_residues()
        connectivity = len(self.interactions) * 2 / len(residues) if residues else 0
        
        # Mean frequency
        mean_freq = sum(i.frequency for i in self.interactions) / len(self.interactions)
        
        return {
            'n_interactions': len(self.interactions),
            'n_residues': len(residues),
            'interaction_types': type_counts,
            'mean_frequency': mean_freq,
            'connectivity': connectivity,
        }
    
    def visualize(self, output_path: str, **kwargs) -> None:
        """
        Generate visualization of the network.
        
        Args:
            output_path: Path to save visualization output
            **kwargs: Additional visualization parameters
                - format: Output format ('png', 'svg', 'html')
                - layout: Network layout algorithm
        
        Note:
            For advanced visualization, export to NetworkX using to_networkx()
            and use your preferred visualization library.
        """
        # Basic implementation - can be extended
        raise NotImplementedError(
            "Visualization not yet implemented. Use to_networkx() to export "
            "the network and visualize with NetworkX or your preferred library."
        )
    
    def to_networkx(self):
        """
        Convert to a NetworkX graph for advanced analysis.
        
        Returns:
            NetworkX Graph object with residues as nodes and interactions as edges.
            
        Raises:
            ImportError: If networkx is not installed.
            
        Example:
            >>> network = result.to_network()
            >>> G = network.to_networkx()
            >>> import networkx as nx
            >>> centrality = nx.betweenness_centrality(G)
        """
        try:
            import networkx as nx
        except ImportError:
            raise ImportError(
                "NetworkX is required for graph analysis. "
                "Install with: pip install networkx"
            )
        
        G = nx.Graph()
        
        # Add nodes (residues)
        for residue in self.get_residues():
            G.add_node(residue)
        
        # Add edges (interactions)
        for interaction in self.interactions:
            G.add_edge(
                interaction.residue1,
                interaction.residue2,
                interaction_type=interaction.interaction_type,
                distance=interaction.distance,
                frequency=interaction.frequency,
                weight=interaction.frequency,  # Use frequency as weight
            )
        
        return G
    
    def get_residue_contacts(self, residue: str) -> list:
        """
        Get all contacts involving a specific residue.
        
        Args:
            residue: Residue identifier (e.g., "ALA-42-A")
            
        Returns:
            List of interactions involving this residue.
        """
        return [
            i for i in self.interactions
            if i.residue1 == residue or i.residue2 == residue
        ]
    
    def get_contact_partners(self, residue: str) -> list:
        """
        Get all residues that interact with a specific residue.
        
        Args:
            residue: Residue identifier
            
        Returns:
            List of partner residue identifiers.
        """
        partners = set()
        for interaction in self.interactions:
            if interaction.residue1 == residue:
                partners.add(interaction.residue2)
            elif interaction.residue2 == residue:
                partners.add(interaction.residue1)
        return sorted(list(partners))
    
    def get_interaction_between(self, res1: str, res2: str) -> Optional[list]:
        """
        Get interactions between two specific residues.
        
        Args:
            res1: First residue identifier
            res2: Second residue identifier
            
        Returns:
            List of interactions between these residues (may have multiple types).
        """
        return [
            i for i in self.interactions
            if (i.residue1 == res1 and i.residue2 == res2) or
               (i.residue1 == res2 and i.residue2 == res1)
        ]
    
    def summary(self) -> str:
        """
        Generate a text summary of the network.
        
        Returns:
            Formatted string with network statistics.
        """
        analysis = self.analyze()
        
        lines = [
            f"=== {self.name} ===",
            f"Residues: {analysis['n_residues']}",
            f"Interactions: {analysis['n_interactions']}",
            f"Mean Frequency: {analysis['mean_frequency']:.3f}",
            f"Connectivity: {analysis['connectivity']:.2f} edges/residue",
            "",
            "Interaction Types:",
        ]
        
        for itype, count in sorted(analysis['interaction_types'].items()):
            lines.append(f"  {itype}: {count}")
        
        return "\n".join(lines)
