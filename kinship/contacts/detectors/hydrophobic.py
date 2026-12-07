"""Hydrophobic interaction detector."""

from typing import Optional, List
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.core.interaction_types import InteractionType
from kinship.contacts.detectors.base import (
    InteractionDetector,
    is_ligand,
    is_nucleic,
    names_clause,
    residue_atoms,
)
from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint


from kinship.chemistry.registry import DISULFIDE_CYSTEINES, HYDROPHOBIC_RESIDUES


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
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        if is_nucleic(chemistry1) and is_nucleic(chemistry2):
            return None

        # Skip disulfide-bonded cysteines
        if res1_name in DISULFIDE_CYSTEINES and res2_name in DISULFIDE_CYSTEINES:
            return None

        res1_sc_atoms = self._hydrophobic_atoms(universe, res1_num, chain1, res1_name, chemistry1)
        res2_sc_atoms = self._hydrophobic_atoms(universe, res2_num, chain2, res2_name, chemistry2)
        if res1_sc_atoms is None or res2_sc_atoms is None:
            return None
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
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=_part(chemistry1)),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=_part(chemistry2)),
            InteractionType.HYDROPHOBIC,
            distance=min_dist,
        )]

    @staticmethod
    def _hydrophobic_atoms(universe, res_num, chain, res_name, chemistry):
        """Non-polar atoms of one residue, or None when it has none."""
        if chemistry is not None:
            names = chemistry.hydrophobic_atoms
            return residue_atoms(universe, res_num, chain, names_clause(names)) if names else None
        if res_name not in HYDROPHOBIC_RESIDUES:
            return None
        # Side-chain carbons (excluding the CA and C backbone carbons)
        return residue_atoms(universe, res_num, chain, "name C* and not name CA C")


def _part(chemistry) -> str:
    """Ligands are ``whole``, nucleobase methyls ``bs``, protein side chains ``sc``."""
    if is_ligand(chemistry):
        return "whole"
    return "bs" if is_nucleic(chemistry) else "sc"
