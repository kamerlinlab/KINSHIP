"""Hydrophobic interaction detector."""

from typing import Optional, List
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import InteractionDetector, Interaction, residue_atom_selection
from kinship.core.endpoints import Endpoint


# Hydrophobic residues
HYDROPHOBIC_RESIDUES = (
    "ALA", "VAL", "LEU", "ILE", "PRO", "TRP", "PHE",
    "CYS", "CYX", "MET",
)


class HydrophobicDetector(InteractionDetector):
    """
    Detector for hydrophobic interactions.
    
    Hydrophobic interactions occur between non-polar side chains of
    hydrophobic residues when their carbon atoms are in close proximity.
    
    Attributes:
        cutoff: Distance cutoff between side chain carbons (default: 4.0 Å).
    """
    
    def __init__(self, cutoff: float = 4.0):
        self.cutoff = cutoff
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.HYDROPHOBIC
    
    @property
    def default_cutoff(self) -> float:
        return 4.0
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect hydrophobic interaction between two residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        
        # Check if both residues are hydrophobic
        if res1_name not in HYDROPHOBIC_RESIDUES or res2_name not in HYDROPHOBIC_RESIDUES:
            return None
        
        # Skip disulfide-bonded cysteines
        if res1_name == "CYX" and res2_name == "CYX":
            return None
        
        # Select side chain carbon atoms (excluding CA and C backbone carbons)
        res1_sc_atoms = universe.select_atoms(
            f"name C* and not name CA C and {residue_atom_selection(res1_num, chain1, universe)}"
        )
        res2_sc_atoms = universe.select_atoms(
            f"name C* and not name CA C and {residue_atom_selection(res2_num, chain2, universe)}"
        )
        
        if len(res1_sc_atoms) == 0 or len(res2_sc_atoms) == 0:
            return None
        
        # Calculate distances
        dists = distances.distance_array(
            res1_sc_atoms.positions, res2_sc_atoms.positions,
            box=universe.dimensions
        )
        
        min_dist = dists.min()
        if min_dist > self.cutoff:
            return None
        
        return [Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
            InteractionType.HYDROPHOBIC,
            distance=min_dist,
        )]
