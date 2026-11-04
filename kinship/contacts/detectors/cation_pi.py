"""Cation-pi interaction detector."""

from typing import Optional, List
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import InteractionDetector, Interaction, residue_atoms
from kinship.core.endpoints import Endpoint
from kinship.contacts.geometry_utils import angle_between_vectors, normal_vector_from_3_atoms


# Cation atoms
CAT_PI_RES_ATOMS_CATION = {
    "LYS": "NZ",
    "LYSH": "NZ",
    "ARG": "CZ",
    "HIP": "CG",
    "HSP": "CG",
    "HISH": "CG",
}

# For ARG, we also need the guanidinium plane atoms
CAT_PI_RES_ATOMS_CATION_COM = "NH1 NH2 NE"  # Only for ARG

# Aromatic ring atoms (same as pi-pi)
CAT_PI_RES_ATOMS_PI = {
    "TRP": "CE2 CE3 CH2",  # 6-membered ring
    "TYR": "CG CE1 CE2",
    "PTR": "CG CE1 CE2",
    "PHE": "CG CE1 CE2",
    "HIE": "CG CD2 CE1",
    "HISA": "CG CD2 CE1",
    "HISB": "CG CD2 CE1",
    "HISD": "CG CD2 CE1",
    "HISE": "CG CD2 CE1",
    "HISH": "CG CD2 CE1",
    "HID": "CG CD2 CE1",
    "HIP": "CG CD2 CE1",
    "HIS": "CG CD2 CE1",
    "HSE": "CG CD2 CE1",
    "HSD": "CG CD2 CE1",
    "HSP": "CG CD2 CE1",
}


class CationPiDetector(InteractionDetector):
    """
    Detector for cation-pi interactions.
    
    Cation-pi interactions occur between positively charged residues (LYS, ARG)
    and aromatic rings (TRP, TYR, PHE, HIS).
    
    Based on definitions from: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8338773/
    
    Attributes:
        cutoff: Maximum cation-to-ring-center distance (default: 6.0 Å).
        angle_tolerance: Allowed deviation from ideal angles (default: 30°).
    """
    
    THETA_1_IDEAL = 0  # Cation above/below ring plane
    THETA_2_STACKED_IDEAL = 0  # For ARG stacked
    THETA_2_TSHAPED_IDEAL = 90  # For ARG T-shaped
    
    def __init__(self, cutoff: float = 6.0, angle_tolerance: float = 30.0):
        self.cutoff = cutoff
        self.angle_tolerance = angle_tolerance
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.CATION_PI
    
    @property
    def default_cutoff(self) -> float:
        return 6.0
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect cation-pi interaction between two residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        
        # Determine which residue is cation and which is aromatic
        cation_res_num = None
        pi_res_num = None
        cation_res_name = None
        pi_res_name = None
        
        if res1_name in CAT_PI_RES_ATOMS_CATION and res2_name in CAT_PI_RES_ATOMS_PI:
            cation_res_num, pi_res_num = res1_num, res2_num
            cation_res_name, pi_res_name = res1_name, res2_name
            cation_chain, pi_chain = chain1, chain2
        elif res1_name in CAT_PI_RES_ATOMS_PI and res2_name in CAT_PI_RES_ATOMS_CATION:
            cation_res_num, pi_res_num = res2_num, res1_num
            cation_res_name, pi_res_name = res2_name, res1_name
            cation_chain, pi_chain = chain2, chain1
        else:
            return None  # Not a valid cation-pi pair
        
        # Select atoms
        cation_atom = residue_atoms(
            universe, cation_res_num, cation_chain, f"name {CAT_PI_RES_ATOMS_CATION[cation_res_name]}"
        )
        pi_atoms = residue_atoms(
            universe, pi_res_num, pi_chain, f"name {CAT_PI_RES_ATOMS_PI[pi_res_name]}"
        )
        
        if len(cation_atom) == 0 or len(pi_atoms) < 3:
            return None
        
        # Distance check (cation to aromatic ring center)
        pi_com = pi_atoms.center_of_mass()
        cp_dist = np.linalg.norm(pi_com - cation_atom.positions[0])
        
        if cp_dist > self.cutoff:
            return None
        
        # Angle calculations
        arom_normal = normal_vector_from_3_atoms(pi_atoms.positions)
        arom_cation_vector = pi_com - cation_atom.positions[0]
        
        theta_1 = angle_between_vectors(arom_normal, arom_cation_vector)
        delta_theta_1 = min(
            abs(theta_1 - self.THETA_1_IDEAL),
            abs(theta_1 - self.THETA_1_IDEAL - 180)
        )
        
        if delta_theta_1 > self.angle_tolerance:
            return None  # Cation not above/below the ring plane
        
        # For ARG, check theta_2 (guanidinium plane orientation)
        if cation_res_name != "ARG":
            return [Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
                InteractionType.CATION_PI,
                distance=cp_dist,
            )]
        
        # For ARG, check theta_2 (guanidinium plane orientation)
        arg_com_atoms = residue_atoms(
            universe, cation_res_num, cation_chain, f"name {CAT_PI_RES_ATOMS_CATION_COM}"
        )
        
        if len(arg_com_atoms) < 3:
            return None
        
        cation_normal = normal_vector_from_3_atoms(arg_com_atoms.positions)
        theta_2 = angle_between_vectors(cation_normal, arom_normal)
        
        # Check if stacked or T-shaped
        delta_stacked = min(
            abs(theta_2 - self.THETA_2_STACKED_IDEAL),
            abs(theta_2 - self.THETA_2_STACKED_IDEAL - 180)
        )
        delta_tshaped = min(
            abs(theta_2 - self.THETA_2_TSHAPED_IDEAL),
            abs(theta_2 - self.THETA_2_TSHAPED_IDEAL - 180)
        )
        
        if delta_stacked <= self.angle_tolerance or delta_tshaped <= self.angle_tolerance:
            return [Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
                InteractionType.CATION_PI,
                distance=cp_dist,
                metadata={"subtype": "stacked" if delta_stacked <= self.angle_tolerance else "t_shaped"},
            )]
        
        return None  # Failed angle criteria
