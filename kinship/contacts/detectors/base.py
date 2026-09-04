"""Base class for interaction detectors."""

from abc import ABC, abstractmethod
from typing import Optional, List
from MDAnalysis import Universe

from kinship.core.interaction import Interaction
from kinship.contacts.interaction_types import InteractionType

class InteractionDetector(ABC):
    """Abstract base class for interaction detectors.
    
    Each detector is responsible for identifying a specific type of
    non-covalent interaction between residue pairs.
    """
    
    @property
    @abstractmethod
    def interaction_type(self) -> InteractionType:
        """The type of interaction this detector identifies."""
        pass
    
    @property
    @abstractmethod
    def default_cutoff(self) -> float:
        """Default distance cutoff for this interaction type."""
        pass
    
    @abstractmethod
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
    ) -> Optional[List[Interaction]]:
        """
        Detect if an interaction exists between two residues.
        
        Args:
            res1_num: First residue number (1-indexed).
            res2_num: Second residue number (1-indexed).
            universe: MDAnalysis Universe object.
            
        Returns:
            List of Interaction objects if interaction(s) found,
            None otherwise.
        """
        pass
    
    def _get_residue_name(self, res_num: int, universe: Universe) -> str:
        """Get residue name by residue number.
        
        Uses MDAnalysis selection to find the residue by its actual resid,
        not by array index.
        """
        residue = universe.select_atoms(f"resid {res_num}").residues
        if len(residue) == 0:
            raise ValueError(f"Residue number {res_num} not found in structure")
        return residue[0].resname
