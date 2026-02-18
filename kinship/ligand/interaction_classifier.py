"""
Interaction type classifier based on SAPT energy components.

This module classifies protein-ligand interactions into standard types
(hydrogen bond, salt bridge, hydrophobic, etc.) based on the SAPT0
energy decomposition from AP-Net predictions.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple
from enum import Enum

from kinship.contacts.interaction_types import InteractionType


@dataclass
class SAPTComponents:
    """SAPT0 energy components for an interaction."""
    elst: float  # Electrostatic
    exch: float  # Exchange (Pauli repulsion)
    ind: float   # Induction/polarization
    disp: float  # Dispersion
    
    @property
    def total(self) -> float:
        """Total interaction energy."""
        return self.elst + self.exch + self.ind + self.disp
    
    @property
    def attractive(self) -> float:
        """Sum of attractive components (Elst + Ind + Disp)."""
        return self.elst + self.ind + self.disp
    
    @property
    def is_attractive(self) -> bool:
        """Whether the interaction is net attractive."""
        return self.total < 0
    
    def dominant_component(self) -> str:
        """Return the dominant attractive component."""
        components = {
            'elst': abs(self.elst) if self.elst < 0 else 0,
            'ind': abs(self.ind) if self.ind < 0 else 0,
            'disp': abs(self.disp) if self.disp < 0 else 0,
        }
        return max(components, key=components.get)


class InteractionClassifier:
    """
    Classify interactions based on SAPT energy components and atomic properties.
    
    Classification rules based on physical understanding of SAPT components:
    
    - Salt Bridge: Strong electrostatic, involves charged groups (N+, O-)
    - Hydrogen Bond: Significant Elst + Ind, involves H bonded to N/O
    - Hydrophobic: Dispersion-dominated, C-C interactions
    - Pi-Pi: Dispersion-dominated, aromatic carbons
    - Cation-Pi: Electrostatic + dispersion, cation near aromatic
    - VDW: General weak interactions
    
    Attributes:
        elst_threshold: Threshold for significant electrostatic (kcal/mol)
        disp_threshold: Threshold for significant dispersion (kcal/mol)
        hbond_threshold: Combined Elst+Ind threshold for H-bonds (kcal/mol)
        distance_cutoff: Maximum distance for interaction (Å)
    """
    
    # Atoms that can be H-bond donors (H attached to N/O)
    HBOND_DONORS = {'H'}  # When bonded to N or O
    # Atoms that can be H-bond acceptors
    HBOND_ACCEPTORS = {'N', 'O', 'F'}
    # Aromatic carbons (would need connectivity info for proper detection)
    AROMATIC_ELEMENTS = {'C'}
    # Hydrophobic elements
    HYDROPHOBIC_ELEMENTS = {'C', 'S'}
    
    def __init__(
        self,
        elst_threshold: float = -2.0,
        disp_threshold: float = -0.5,
        hbond_threshold: float = -1.5,
        energy_threshold: float = -0.1,
        distance_cutoff: float = 5.0,
    ):
        """
        Initialize classifier with thresholds.
        
        Args:
            elst_threshold: Minimum |Elst| for salt bridge classification
            disp_threshold: Minimum |Disp| for hydrophobic classification
            hbond_threshold: Minimum |Elst + Ind| for H-bond classification
            energy_threshold: Minimum |Total| to consider as interaction
            distance_cutoff: Maximum distance for any interaction
        """
        self.elst_threshold = elst_threshold
        self.disp_threshold = disp_threshold
        self.hbond_threshold = hbond_threshold
        self.energy_threshold = energy_threshold
        self.distance_cutoff = distance_cutoff
    
    def classify(
        self,
        sapt: SAPTComponents,
        element_a: str,
        element_b: str,
        distance: float,
        is_donor_a: bool = False,
        is_donor_b: bool = False,
        is_aromatic_a: bool = False,
        is_aromatic_b: bool = False,
        is_charged_a: bool = False,
        is_charged_b: bool = False,
    ) -> Optional[InteractionType]:
        """
        Classify an atom pair interaction based on SAPT components.
        
        Args:
            sapt: SAPT energy components
            element_a: Element symbol of atom A (ligand)
            element_b: Element symbol of atom B (protein)
            distance: Distance between atoms in Angstroms
            is_donor_a: Whether atom A is an H-bond donor (H bonded to N/O)
            is_donor_b: Whether atom B is an H-bond donor
            is_aromatic_a: Whether atom A is in an aromatic ring
            is_aromatic_b: Whether atom B is in an aromatic ring
            is_charged_a: Whether atom A is formally charged
            is_charged_b: Whether atom B is formally charged
            
        Returns:
            InteractionType or None if no significant interaction
        """
        # Check basic criteria
        if distance > self.distance_cutoff:
            return None
        if sapt.total > self.energy_threshold:
            return None  # Not attractive enough
        
        # Get dominant component
        dominant = sapt.dominant_component()
        
        # Check for salt bridge (strong electrostatic between charged atoms)
        if (sapt.elst < self.elst_threshold and 
            (is_charged_a or is_charged_b) and
            dominant == 'elst'):
            return InteractionType.SALT_BRIDGE
        
        # Check for hydrogen bond
        # H-bond: H donor to acceptor, significant Elst + Ind
        is_potential_hbond = (
            (element_a == 'H' and element_b in self.HBOND_ACCEPTORS) or
            (element_b == 'H' and element_a in self.HBOND_ACCEPTORS) or
            (is_donor_a and element_b in self.HBOND_ACCEPTORS) or
            (is_donor_b and element_a in self.HBOND_ACCEPTORS)
        )
        if is_potential_hbond and (sapt.elst + sapt.ind) < self.hbond_threshold:
            return InteractionType.HBOND
        
        # Check for pi-pi stacking (aromatic-aromatic, dispersion dominated)
        if is_aromatic_a and is_aromatic_b and dominant == 'disp':
            return InteractionType.PI_PI
        
        # Check for cation-pi
        if ((is_charged_a and is_aromatic_b) or (is_charged_b and is_aromatic_a)):
            if sapt.elst < -0.5 and sapt.disp < -0.3:
                return InteractionType.CATION_PI
        
        # Check for hydrophobic (C-C dispersion)
        if (element_a in self.HYDROPHOBIC_ELEMENTS and 
            element_b in self.HYDROPHOBIC_ELEMENTS and
            sapt.disp < self.disp_threshold and
            dominant == 'disp'):
            return InteractionType.HYDROPHOBIC
        
        # Default to VDW for any other attractive interaction
        if sapt.is_attractive:
            return InteractionType.VDW
        
        return None
    
    def classify_simple(
        self,
        sapt: SAPTComponents,
        element_a: str,
        element_b: str,
        distance: float,
    ) -> Optional[InteractionType]:
        """
        Simplified classification using only elements and SAPT components.
        
        This method makes reasonable guesses without detailed connectivity info.
        """
        if distance > self.distance_cutoff:
            return None
        if sapt.total > self.energy_threshold:
            return None
            
        dominant = sapt.dominant_component()
        
        # Strong electrostatic with N or O suggests salt bridge or H-bond
        if sapt.elst < self.elst_threshold:
            has_no = (element_a in {'N', 'O'} or element_b in {'N', 'O'})
            has_h = (element_a == 'H' or element_b == 'H')
            
            if has_h and has_no:
                return InteractionType.HBOND
            elif has_no:
                return InteractionType.SALT_BRIDGE
        
        # Moderate Elst + Ind with H suggests H-bond
        if (sapt.elst + sapt.ind) < self.hbond_threshold:
            has_h = (element_a == 'H' or element_b == 'H')
            has_acceptor = (element_a in self.HBOND_ACCEPTORS or 
                          element_b in self.HBOND_ACCEPTORS)
            if has_h and has_acceptor:
                return InteractionType.HBOND
        
        # Dispersion-dominated C-C is hydrophobic
        if dominant == 'disp' and sapt.disp < self.disp_threshold:
            if element_a == 'C' and element_b == 'C':
                return InteractionType.HYDROPHOBIC
        
        # Default VDW
        if sapt.is_attractive:
            return InteractionType.VDW
            
        return None


def classify_interaction(
    elst: float,
    exch: float,
    ind: float,
    disp: float,
    element_a: str,
    element_b: str,
    distance: float,
    classifier: Optional[InteractionClassifier] = None,
) -> Optional[InteractionType]:
    """
    Convenience function to classify a single interaction.
    
    Args:
        elst, exch, ind, disp: SAPT energy components in kcal/mol
        element_a, element_b: Element symbols
        distance: Distance in Angstroms
        classifier: Optional classifier instance (uses default if None)
        
    Returns:
        InteractionType or None
    """
    if classifier is None:
        classifier = InteractionClassifier()
    
    sapt = SAPTComponents(elst=elst, exch=exch, ind=ind, disp=disp)
    return classifier.classify_simple(sapt, element_a, element_b, distance)
