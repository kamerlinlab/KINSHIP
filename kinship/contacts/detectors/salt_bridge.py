"""Salt bridge interaction detector."""

from typing import Optional, List
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import _RESIDUE_CACHE, InteractionDetector, Interaction, residue_atoms
from kinship.core.endpoints import Endpoint


# Atom definitions for salt bridge detection
SB_RES_ATOMS_POSITIVE = {
    "LYS": "NZ",
    "LYSH": "NZ",
    "ARG": "NE NH1 NH2",
    "HIP": "ND1 NE2",
    "HSP": "ND1 NE2",
    "HISH": "ND1 NE2",
}
_PHOSPHATE_OXYGENS = "OP1 OP2 OP3 O1P O2P O3P O4P"
SB_RES_ATOMS_NEGATIVE = {
    "ASP": "OD1 OD2",
    "GLU": "OE1 OE2",
    "AS4": "OD1 OD2",
    "GL4": "OE1 OE2",
    "CYM": "SG",
    "SEP": f"OG {_PHOSPHATE_OXYGENS}",
    "TPO": f"OG1 {_PHOSPHATE_OXYGENS}",
    "PTR": f"OH OG {_PHOSPHATE_OXYGENS}",
    "CSP": f"SG {_PHOSPHATE_OXYGENS}",
}


def _c_terminal_resids(universe) -> set:
    """Residue numbers that carry an OXT atom, cached with the residue selections."""
    cache = universe.__dict__.setdefault(_RESIDUE_CACHE, {})
    if "c_terminal" not in cache:
        cache["c_terminal"] = set(universe.select_atoms("name OXT").resids.tolist())
    return cache["c_terminal"]


class SaltBridgeDetector(InteractionDetector):
    """
    Detector for salt bridge interactions.
    
    Salt bridges form between positively charged residues (LYS, ARG, HIP, HSP)
    and negatively charged residues (ASP, GLU, CYM, phosphates, AS4/GL4), as well
    as with C-terminal carboxyl groups.
    
    Attributes:
        cutoff: Distance cutoff in Ångströms (default: 4.5).
        include_c_terminal: Whether to detect C-terminal salt bridges.
    """
    
    def __init__(self, cutoff: float = 4.5, include_c_terminal: bool = True):
        self.cutoff = cutoff
        self.include_c_terminal = include_c_terminal
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.SALT_BRIDGE
    
    @property
    def default_cutoff(self) -> float:
        return 4.5
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect salt bridge between two residues."""
        results = []
        
        # Check standard salt bridge
        result = self._check_salt_bridge(res1_num, res2_num, universe, chain1, chain2)
        if result:
            results.append(result)
        
        # Check C-terminal salt bridge
        if self.include_c_terminal:
            result = self._check_c_terminal_salt_bridge(
                res1_num, res2_num, universe, chain1, chain2
            )
            if result:
                results.append(result)
        
        return results if results else None
    
    def _check_salt_bridge(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[Interaction]:
        """Check for standard salt bridge between charged residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        
        # Determine which is positive and which is negative
        if res1_name in SB_RES_ATOMS_POSITIVE and res2_name in SB_RES_ATOMS_NEGATIVE:
            pos_atoms_str = SB_RES_ATOMS_POSITIVE[res1_name]
            neg_atoms_str = SB_RES_ATOMS_NEGATIVE[res2_name]
            pos_res_num, neg_res_num = res1_num, res2_num
            pos_chain, neg_chain = chain1, chain2
        elif res1_name in SB_RES_ATOMS_NEGATIVE and res2_name in SB_RES_ATOMS_POSITIVE:
            neg_atoms_str = SB_RES_ATOMS_NEGATIVE[res1_name]
            pos_atoms_str = SB_RES_ATOMS_POSITIVE[res2_name]
            neg_res_num, pos_res_num = res1_num, res2_num
            neg_chain, pos_chain = chain1, chain2
        else:
            return None  # Not a valid salt bridge pair
        
        # Select atoms
        pos_atoms = residue_atoms(universe, pos_res_num, pos_chain, f"name {pos_atoms_str}")
        neg_atoms = residue_atoms(universe, neg_res_num, neg_chain, f"name {neg_atoms_str}")
        
        if len(pos_atoms) == 0 or len(neg_atoms) == 0:
            return None
        
        # Calculate distances
        dists = distances.distance_array(
            pos_atoms.positions, neg_atoms.positions, box=universe.dimensions
        )
        
        min_dist = dists.min()
        if min_dist > self.cutoff:
            return None
        
        return Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
            InteractionType.SALT_BRIDGE,
            distance=min_dist,
        )
    
    def _check_c_terminal_salt_bridge(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[Interaction]:
        """Check for salt bridge with C-terminal carboxyl group."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        
        # Find C-terminal residues
        c_term_residues = _c_terminal_resids(universe)
        
        # Check if one residue is C-terminal and other is positive
        if res1_num in c_term_residues and res2_name in SB_RES_ATOMS_POSITIVE:
            c_term_num, pos_num = res1_num, res2_num
            c_term_name, pos_name = res1_name, res2_name
            c_term_part, pos_part = "mc", "sc"
        elif res2_num in c_term_residues and res1_name in SB_RES_ATOMS_POSITIVE:
            c_term_num, pos_num = res2_num, res1_num
            c_term_name, pos_name = res2_name, res1_name
            c_term_part, pos_part = "mc", "sc"
        else:
            return None
        
        # Select atoms
        c_term_chain = chain1 if res1_num == c_term_num else chain2
        pos_chain = chain2 if res1_num == c_term_num else chain1
        c_term_atoms = residue_atoms(universe, c_term_num, c_term_chain, "name O OXT")
        pos_atoms = residue_atoms(universe, pos_num, pos_chain, f"name {SB_RES_ATOMS_POSITIVE[pos_name]}")
        
        if len(c_term_atoms) == 0 or len(pos_atoms) == 0:
            return None
        
        dists = distances.distance_array(
            c_term_atoms.positions, pos_atoms.positions, box=universe.dimensions
        )
        
        min_dist = dists.min()
        if min_dist > self.cutoff:
            return None
        
        # Determine part order based on residue order
        if res1_num == c_term_num:
            return Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="mc"),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
                InteractionType.SALT_BRIDGE,
                distance=min_dist,
            )
        else:
            return Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="mc"),
                InteractionType.SALT_BRIDGE,
                distance=min_dist,
            )
