"""Base class for interaction networks."""

from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
from kinship.contacts.detectors.base import Interaction
from dataclasses import dataclass, field


''' #Deleting this interaction class to favor instead the Interaction class from base.py
@dataclass
class Interaction:
    """Represents a non-covalent interaction between two residues."""
    
    residue1: str  # Format: "ResName-ResNum-Chain"
    residue2: str  # Format: "ResName-ResNum-Chain"
    interaction_type: str  # e.g., "hydrogen_bond", "salt_bridge", "hydrophobic"
    distance: float
    frequency: float = 1.0  # Fraction of frames where interaction is present
    energy: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self):
        """Make Interaction hashable for use in sets."""
        return hash((self.residue1, self.residue2, self.interaction_type))
    
    def __eq__(self, other):
        """Check equality based on residues and interaction type."""
        if not isinstance(other, Interaction):
            return False
        return (self.residue1 == other.residue1 and 
                self.residue2 == other.residue2 and 
                self.interaction_type == other.interaction_type)
    
    def to_key(self) -> Tuple[str, str, str]:
        """Return a hashable key tuple for this interaction."""
        return (self.residue1, self.residue2, self.interaction_type)
'''

class InteractionNetwork:
    """
    Base class for protein interaction networks.
    
    This class provides a concrete implementation for storing and querying
    protein interaction networks. It serves as the foundation for specialized
    network classes (KINSHIPNetwork, KINNetwork, KIFNetwork).
    
    Attributes:
        name (str): Name of the network
        interactions (List[Interaction]): List of interactions in the network
        metadata (Dict): Additional metadata about the network
    
    Example:
        >>> network = InteractionNetwork("my_network")
        >>> network.add_interaction(interaction)
        >>> df = network.to_dataframe()
    """
    
    def __init__(self, name: str = "InteractionNetwork"):
        """
        Initialize an InteractionNetwork.
        
        Args:
            name: Name identifier for this network
        """
        self.name = name
        self.interactions: List[Interaction] = []
        self.metadata: Dict[str, Any] = {}
        self._interaction_df: Optional[pd.DataFrame] = None
    
    def add_interaction(self, interaction: Interaction) -> None:
        """
        Add an interaction to the network.
        
        Args:
            interaction: Interaction object to add
        """
        self.interactions.append(interaction)
        self._interaction_df = None  # Invalidate cache
    
    def add_interactions(self, interactions: List[Interaction]) -> None:
        """
        Add multiple interactions to the network.
        
        Args:
            interactions: List of Interaction objects to add
        """
        self.interactions.extend(interactions)
        self._interaction_df = None  # Invalidate cache
    
    def get_interactions(self, 
                        interaction_type: Optional[str] = None,
                        min_frequency: float = 0.0) -> List[Interaction]:
        """
        Get interactions, optionally filtered by type and frequency.
        
        Args:
            interaction_type: Filter by specific interaction type
            min_frequency: Minimum frequency threshold
            
        Returns:
            List of filtered interactions
        """
        filtered = self.interactions

        if interaction_type:
            type_str = interaction_type.to_string() if hasattr(interaction_type, 'to_string') else str(interaction_type)
            filtered = [i for i in filtered if i.interaction_type.to_string() == type_str]
        
        if min_frequency > 0:
            filtered = [i for i in filtered if i.occupancy >= min_frequency]
        
        return filtered
    

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert interactions to a pandas DataFrame.
        
        Returns:
            DataFrame with interaction data
        """
        if self._interaction_df is None:
            data = []
            for interaction in self.interactions:
                data.append({
                    "residue1": interaction.residue1,
                    "residue2": interaction.residue2,
                    "res1_name": interaction.res1_name,
                    "res1_num": interaction.res1_num,
                    "res2_name": interaction.res2_name,
                    "res2_num": interaction.res2_num,
                    "interaction_type": interaction.interaction_type.to_string(),
                    "res1_part": interaction.res1_part,
                    "res2_part": interaction.res2_part,
                    "distance": interaction.distance,
                    "occupancy": interaction.occupancy,
                })
            self._interaction_df = pd.DataFrame(data)
        
        return self._interaction_df
    
    def get_residues(self) -> List[str]:
        """
        Get list of unique residues involved in interactions.
        
        Returns:
            List of unique residue identifiers
        """
        residues = set()
        for interaction in self.interactions:
            # Create residue identifiers from Interaction fields
            res1_id = f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}"
            res2_id = f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}"
            residues.add(res1_id)
            residues.add(res2_id)
        return sorted(list(residues))
    
    def get_residue_contacts(self, residue: str) -> List[Interaction]:
        """
        Get all interactions involving a specific residue.
        
        Args:
            residue: Residue identifier (e.g., "ALA-1-A")
            
        Returns:
            List of interactions involving this residue
        """
        result = []
        for i in self.interactions:
            res1_id = f"{i.res1_name}-{i.res1_num}-{i.chain1}"
            res2_id = f"{i.res2_name}-{i.res2_num}-{i.chain2}"
            if res1_id == residue or res2_id == residue:
                result.append(i)
        return result
    
    def get_contact_partners(self, residue: str) -> List[str]:
        """
        Get all residues that contact a specific residue.
        
        Args:
            residue: Residue identifier (e.g., "ALA-1-A")
            
        Returns:
            List of partner residue identifiers
        """
        partners = []
        for interaction in self.interactions:
            res1_id = f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}"
            res2_id = f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}"
            if res1_id == residue:
                partners.append(res2_id)
            elif res2_id == residue:
                partners.append(res1_id)
        return partners
    
    def get_interaction_count(self) -> int:
        """
        Get total number of interactions in the network.
        
        Returns:
            Number of interactions
        """
        return len(self.interactions)
    
    def filter_by_frequency(self, min_frequency: float) -> 'InteractionNetwork':
        """
        Create a new network with only high-frequency interactions.
        
        Args:
            min_frequency: Minimum frequency threshold (0.0 to 1.0)
            
        Returns:
            New InteractionNetwork with filtered interactions
        """
        filtered_network = self.__class__(name=f"{self.name}_filtered_{min_frequency}")
        filtered_interactions = self.get_interactions(min_frequency=min_frequency)
        filtered_network.add_interactions(filtered_interactions)
        filtered_network.metadata = self.metadata.copy()
        return filtered_network
    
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
        type_counts: Dict[str, int] = {}
        for interaction in self.interactions:
            t = interaction.interaction_type.to_string()
            type_counts[t] = type_counts.get(t, 0) + 1
        
        # Calculate connectivity
        residues = self.get_residues()
        connectivity = len(self.interactions) * 2 / len(residues) if residues else 0
        
        # Mean frequency (using occupancy)
        mean_freq = sum(i.occupancy for i in self.interactions) / len(self.interactions)
        
        return {
            'n_interactions': len(self.interactions),
            'n_residues': len(residues),
            'interaction_types': type_counts,
            'mean_frequency': mean_freq,
            'connectivity': connectivity,
        }
    
    def to_networkx(self):
        """
        Convert to a NetworkX graph for advanced analysis.
        
        Returns:
            NetworkX Graph object with residues as nodes and interactions as edges.
            
        Raises:
            ImportError: If networkx is not installed.
        """
        try:
            import networkx as nx
        except ImportError:
            raise ImportError("NetworkX is required for this feature. Install with: pip install networkx")
        
        G = nx.Graph()
        
        # Add nodes (residues)
        for residue in self.get_residues():
            G.add_node(residue)
        
        # Add edges (interactions)
        for interaction in self.interactions:
            res1_id = f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}"
            res2_id = f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}"
            G.add_edge(
                res1_id,
                res2_id,
                interaction_type=interaction.interaction_type.to_string(),
                distance=interaction.distance,
                occupancy=interaction.occupancy,
                weight=interaction.occupancy,  # Also include as weight for graph algorithms
            )
        
        return G

    def __repr__(self) -> str:
        """String representation of the network."""
        return (f"{self.__class__.__name__}(name='{self.name}', "
                f"interactions={len(self.interactions)}, "
                f"residues={len(self.get_residues())})")
    
    def __len__(self) -> int:
        """Return number of interactions."""
        return len(self.interactions)
