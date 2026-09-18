"""Pi-pi stacking interaction detector."""

from typing import Optional, List
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import InteractionDetector, Interaction, residue_atom_selection
from kinship.core.endpoints import Endpoint
from kinship.contacts.geometry_utils import angle_between_vectors, normal_vector_from_3_atoms


# Aromatic ring atoms for pi-pi detection
# Using 3 atoms to define the aromatic plane
PI_PI_RES_ATOMS = {
    "TYR": "CG CE1 CE2",
    "PHE": "CG CE1 CE2",
    "PTR": "CG CE1 CE2",
    "TRP": "CG CD2 NE1",  # 5-membered ring
    "HIE": "CG CD2 CE1",
    "HID": "CG CD2 CE1",
    "HIP": "CG CD2 CE1",
    "HIS": "CG CD2 CE1",
    "HSE": "CG CD2 CE1",
    "HSD": "CG CD2 CE1",
    "HSP": "CG CD2 CE1",
}


class PiPiDetector(InteractionDetector):
    """
    Detector for pi-pi stacking interactions.
    
    Pi-pi interactions occur between aromatic rings and can be classified as:
    - Stacked (parallel): rings are parallel
    - T-shaped: rings are perpendicular
    - Intermediate: rings are at an angle between stacked and T-shaped
    
    Based on definitions from: https://link.springer.com/article/10.1007/s12539-015-0263-z
    
    Attributes:
        dist_cutoff: Maximum center-of-mass distance (default: 7.2 Å).
        detailed_classification: Whether to report specific pi-pi types.
    """
    
    # Angle ranges for classification
    GAMMA_STACK_RANGE = (-30, 30)  # Parallel/stacked
    GAMMA_TSHAPED_RANGE = (50, 130)  # T-shaped
    
    def __init__(self, dist_cutoff: float = 7.2, detailed_classification: bool = False):
        self.dist_cutoff = dist_cutoff
        self.detailed_classification = detailed_classification
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.PI_PI
    
    @property
    def default_cutoff(self) -> float:
        return 7.2
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect pi-pi stacking between two residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        
        # Check if both residues have aromatic rings
        if res1_name not in PI_PI_RES_ATOMS or res2_name not in PI_PI_RES_ATOMS:
            return None
        
        # Select aromatic ring atoms
        res1_atoms = universe.select_atoms(
            f"name {PI_PI_RES_ATOMS[res1_name]} and {residue_atom_selection(res1_num, chain1, universe)}"
        )
        res2_atoms = universe.select_atoms(
            f"name {PI_PI_RES_ATOMS[res2_name]} and {residue_atom_selection(res2_num, chain2, universe)}"
        )
        
        if len(res1_atoms) < 3 or len(res2_atoms) < 3:
            return None
        
        # Calculate center-of-mass distance
        res1_com = res1_atoms.center_of_mass()
        res2_com = res2_atoms.center_of_mass()
        com_dist = np.linalg.norm(res1_com - res2_com)
        
        if com_dist > self.dist_cutoff:
            return None
        
        # Calculate normal vectors and angles
        res1_normal = normal_vector_from_3_atoms(res1_atoms.positions)
        res2_normal = normal_vector_from_3_atoms(res2_atoms.positions)
        pi_pi_vector = res1_com - res2_com
        
        # Calculate theta and delta angles
        theta = angle_between_vectors(res1_normal, pi_pi_vector) - 90
        delta = angle_between_vectors(res2_normal, pi_pi_vector) - 90
        
        # Correct for periodicity
        theta_corrected = min(abs(theta), abs(theta - 180))
        delta_corrected = min(abs(delta), abs(delta - 180))
        
        # If both theta and delta are close to 0, no pi overlap
        if theta_corrected <= 30 and delta_corrected <= 30:
            return None
        
        # Create base interaction
        metadata = {}
        
        if self.detailed_classification:
            # Determine specific pi-pi type
            gamma = angle_between_vectors(res1_normal, res2_normal)
            gamma_corrected = min(abs(gamma), abs(gamma - 180))
            
            if self.GAMMA_TSHAPED_RANGE[0] <= gamma_corrected <= self.GAMMA_TSHAPED_RANGE[1]:
                metadata["subtype"] = "t_shaped"
            elif self.GAMMA_STACK_RANGE[0] <= gamma_corrected <= self.GAMMA_STACK_RANGE[1]:
                if theta_corrected >= 80 or delta_corrected >= 80:
                    metadata["subtype"] = "stacked_face_to_face"
                else:
                    metadata["subtype"] = "stacked_offset"
            else:
                metadata["subtype"] = "intermediate"
        
        return [Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
            InteractionType.PI_PI,
            distance=com_dist,
            metadata=metadata,
        )]
