"""Van der Waals interaction detector."""

from typing import Optional, List, Set
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

from kinship.chemistry.registry import PROTEIN_BACKBONE_ATOMS
from kinship.core.interaction_types import InteractionType
from kinship.contacts.detectors.base import (
    InteractionDetector,
    is_ligand,
    nucleic_part_clauses,
    residue_atoms,
)
from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint


class VanDerWaalsDetector(InteractionDetector):
    """
    Detector for Van der Waals interactions.
    
    VdW interactions are the fallback for residue pairs that don't form
    other specific interaction types. This detector classifies which parts
    of the residues (mainchain/sidechain) are involved.
    
    Attributes:
        cutoff: Distance cutoff for VdW contact (default: 4.5 Å).
    """
    
    def __init__(self, cutoff: float = 4.5):
        self.cutoff = cutoff
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.VDW
    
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
        """Detect VdW interactions between two residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        # Select all heavy atoms
        res1_atoms = residue_atoms(universe, res1_num, chain1, "not name H*")
        res2_atoms = residue_atoms(universe, res2_num, chain2, "not name H*")
        
        if len(res1_atoms) == 0 or len(res2_atoms) == 0:
            return None
        
        # Quick check if any atoms are close enough
        all_dists = distance_array(res1_atoms.positions, res2_atoms.positions)
        if all_dists.min() > self.cutoff:
            return None
        
        res1_groups = self._part_groups(universe, res1_num, chain1, res1_name)
        res2_groups = self._part_groups(universe, res2_num, chain2, res2_name)

        # Determine which parts are interacting
        res1_parts: Set[str] = set()
        res2_parts: Set[str] = set()
        overall_min_dist = float('inf')

        for part1, atoms1 in res1_groups.items():
            for part2, atoms2 in res2_groups.items():
                if len(atoms1) == 0 or len(atoms2) == 0:
                    continue
                dist = distance_array(atoms1.positions, atoms2.positions).min()
                if dist <= self.cutoff:
                    res1_parts.add(part1)
                    res2_parts.add(part2)
                    overall_min_dist = min(overall_min_dist, dist)
        
        if not res1_parts or not res2_parts:
            return None
        
        # Combine parts (wc = whole residue when more than one part touches)
        res1_part = "wc" if len(res1_parts) > 1 else next(iter(res1_parts))
        res2_part = "wc" if len(res2_parts) > 1 else next(iter(res2_parts))
        
        return [Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=res1_part),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=res2_part),
            InteractionType.VDW,
            distance=overall_min_dist,
        )]

    def _part_groups(self, universe, res_num, chain, res_name) -> dict:
        """Heavy atoms of each part of one residue.

        Protein: main chain ``mc`` and side chain ``sc`` (none for GLY).
        Nucleotide: phosphate backbone ``bb``, sugar ``su``, and base ``bs``.
        A named ligand is one ``whole`` group.
        """
        chemistry = self._chemistry(universe, res_num, chain, res_name)
        if is_ligand(chemistry):
            return {"whole": residue_atoms(universe, res_num, chain, "not name H*")}
        if chemistry is not None:
            return {
                part: residue_atoms(universe, res_num, chain, clause)
                for part, clause in nucleic_part_clauses(chemistry).items()
            }
        main_chain = " ".join(sorted(PROTEIN_BACKBONE_ATOMS))
        groups = {"mc": residue_atoms(universe, res_num, chain, f"name {main_chain}")}
        if res_name != "GLY":
            groups["sc"] = residue_atoms(universe, res_num, chain, f"not name H* {main_chain}")
        return groups
