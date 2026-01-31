"""Base class for interaction networks."""

from abc import ABC, abstractmethod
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


class InteractionNetwork(ABC):
    """
    Base class for protein interaction networks.
    
    This class provides a common interface for analyzing protein interaction
    networks, whether for conserved interactions (KIN) or conformational
    changes (KIF).
    
    Attributes:
        name (str): Name of the network
        interactions (List[Interaction]): List of interactions in the network
        metadata (Dict): Additional metadata about the network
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
                    'residue1': interaction.residue1,
                    'residue2': interaction.residue2,
                    'interaction_type': interaction.interaction_type,
                    'distance': interaction.distance,
                    'frequency': interaction.frequency,
                    'energy': interaction.energy,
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
    
    @abstractmethod
    def analyze(self) -> Dict[str, Any]:
        """
        Perform analysis on the interaction network.
        
        Returns:
            Dictionary containing analysis results
        """
        pass
    
    @abstractmethod
    def visualize(self, output_path: str, **kwargs) -> None:
        """
        Generate visualization of the network.
        
        Args:
            output_path: Path to save visualization output
            **kwargs: Additional visualization parameters
        """
        pass
    
    def __repr__(self) -> str:
        """String representation of the network."""
        return (f"{self.__class__.__name__}(name='{self.name}', "
                f"interactions={len(self.interactions)}, "
                f"residues={len(self.get_residues())})")
    
    def __len__(self) -> int:
        """Return number of interactions."""
        return len(self.interactions)
