"""Base class for interaction networks."""

from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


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
            filtered = [i for i in filtered if i.interaction_type == interaction_type]
        
        if min_frequency > 0:
            filtered = [i for i in filtered if i.frequency >= min_frequency]
        
        return filtered
    
    def get_occupancies(self) -> Dict[str, float]:
        """
        Calculate occupancy (fraction of frames) for each interaction.
        
        For binary scoring: fraction of frames where interaction is present.
        For sigmoid scoring: fraction of frames where score > 0.
        For continuous scoring: returns mean score values.
        
        Returns:
            Dictionary mapping interaction labels to occupancies/scores.
        """
        if self.scores is None:
            return {i.to_string(): 1.0 for i in self.interactions}
        
        occupancies = {}
        for col in self.scores.columns:

            if self.scoring_type == "continuous":
                # For KIF continuous scores, return the mean score directly
                occupancies[col] = float(self.scores[col].mean())
            elif self.scoring_type == "binary":
                occupancies[col] = (self.scores[col] > 0).mean()
            else:
                # sigmoid or other scoring types
                occupancies[col] = (self.scores[col] > 0).mean()
        return occupancies
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert interactions to a pandas DataFrame.
        
        Returns:
            DataFrame with interaction data
        """
        occupancies = self.get_occupancies()
        if self._interaction_df is None:
            data = []
            for interaction in self.interactions:
                occ_key = interaction.to_string()
                occ = occupancies.get(occ_key)
                if occ is None and self.scores is not None and idx < len(self.scores.columns):
                    # Fall back to column-name based lookup
                    col_key = self.scores.columns[idx]
                    occ = occupancies.get(col_key, 1.0)
                elif occ is None:
                    occ = 1.0
                data.append({
                    "res1_name": interaction.res1_name,
                    "res1_num": interaction.res1_num,
                    "res2_name": interaction.res2_name,
                    "res2_num": interaction.res2_num,
                    "interaction_type": interaction.interaction_type.to_string(),
                    "res1_part": interaction.res1_part,
                    "res2_part": interaction.res2_part,
                    "distance": interaction.distance,
                    "occupancy": occ,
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
            residues.add(interaction.residue1)
            residues.add(interaction.residue2)
        return sorted(list(residues))
    
    def get_residue_contacts(self, residue: str) -> List[Interaction]:
        """
        Get all interactions involving a specific residue.
        
        Args:
            residue: Residue identifier (e.g., "ALA-1-A")
            
        Returns:
            List of interactions involving this residue
        """
        return [i for i in self.interactions 
                if i.residue1 == residue or i.residue2 == residue]
    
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
            if interaction.residue1 == residue:
                partners.append(interaction.residue2)
            elif interaction.residue2 == residue:
                partners.append(interaction.residue1)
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
            G.add_edge(
                interaction.residue1,
                interaction.residue2,
                interaction_type=interaction.interaction_type,
                distance=interaction.distance,
                frequency=interaction.frequency,
                weight=interaction.frequency,  # Also include as weight for graph algorithms
                energy=interaction.energy,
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
