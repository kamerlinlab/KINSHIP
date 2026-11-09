"""Pi-pi stacking interaction detector."""

from typing import Optional, List
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.chemistry.registry import add_custom_atoms
from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import (
    InteractionDetector,
    Interaction,
    is_ligand,
    is_nucleic,
    residue_atoms,
)
from kinship.core.endpoints import Endpoint
from kinship.contacts.geometry_utils import angle_between_vectors, normal_vector_from_3_atoms


# Three atoms define each aromatic plane. Tryptophan has two rings; a stack
# against either one counts.
PI_PI_RES_ATOMS = {
    "TYR": ("CG CE1 CE2",),
    "PHE": ("CG CE1 CE2",),
    "PTR": ("CG CE1 CE2",),
    "TRP": ("CG CD2 NE1", "CD2 CZ2 CE3"),
    "HIE": ("CG CD2 CE1",),
    "HISA": ("CG CD2 CE1",),
    "HISB": ("CG CD2 CE1",),
    "HISD": ("CG CD2 CE1",),
    "HISE": ("CG CD2 CE1",),
    "HISH": ("CG CD2 CE1",),
    "HID": ("CG CD2 CE1",),
    "HIP": ("CG CD2 CE1",),
    "HIS": ("CG CD2 CE1",),
    "HSE": ("CG CD2 CE1",),
    "HSD": ("CG CD2 CE1",),
    "HSP": ("CG CD2 CE1",),
}
add_custom_atoms(PI_PI_RES_ATOMS, "aromatic_rings", lambda rings: tuple(" ".join(ring) for ring in rings))


class PiPiDetector(InteractionDetector):
    """
    Detector for pi-pi stacking interactions.
    
    Pi-pi interactions occur between aromatic rings and can be classified as:
    - Stacked (parallel): rings are parallel
    - T-shaped: rings are perpendicular
    - Intermediate: rings are at an angle between stacked and T-shaped
    
    Based on definitions from: https://link.springer.com/article/10.1007/s12539-015-0263-z
    
    Attributes:
        cutoff: Maximum center-of-mass distance (default: 7.2 Å).
        detailed_classification: Whether to report specific pi-pi types.
    """
    
    # Angle ranges for classification
    GAMMA_STACK_RANGE = (-30, 30)  # Parallel/stacked
    GAMMA_TSHAPED_RANGE = (50, 130)  # T-shaped
    
    def __init__(self, cutoff: float = 7.2, detailed_classification: bool = False):
        self.cutoff = cutoff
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
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        if not aromatic_pair_allowed(chemistry1, chemistry2):
            return None

        res1_rings = self._ring_groups(res1_name, res1_num, chain1, universe, chemistry1)
        res2_rings = self._ring_groups(res2_name, res2_num, chain2, universe, chemistry2)
        if not res1_rings or not res2_rings:
            return None

        best = None
        for res1_atoms in res1_rings:
            for res2_atoms in res2_rings:
                candidate = self._ring_pair(res1_atoms, res2_atoms)
                if candidate is None:
                    continue
                if best is None or candidate[0] < best[0]:
                    best = candidate
        if best is None:
            return None
        com_dist, metadata = best

        return [Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=ring_part(chemistry1)),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=ring_part(chemistry2)),
            InteractionType.PI_PI,
            distance=com_dist,
            metadata=metadata,
        )]

    def _ring_groups(self, res_name, res_num, chain, universe, chemistry=None):
        """Atom groups that define each aromatic ring of one residue.

        Protein rings use three atoms of the ring; ligand and nucleobase rings
        use every ring atom. Either gives the ring center and plane.
        """
        if chemistry is not None:
            ring_names = [" ".join(ring) for ring in chemistry.aromatic_rings]
        else:
            ring_names = PI_PI_RES_ATOMS.get(res_name, ())
        rings = []
        for atom_names in ring_names:
            atoms = residue_atoms(universe, res_num, chain, f"name {atom_names}")
            if len(atoms) >= 3:
                rings.append(atoms)
        return rings

    def _ring_pair(self, res1_atoms, res2_atoms):
        """Distance and subtype for one ring pair, or None when it does not stack."""
        res1_com = res1_atoms.center_of_mass()
        res2_com = res2_atoms.center_of_mass()
        com_dist = float(np.linalg.norm(res1_com - res2_com))
        if com_dist > self.cutoff:
            return None

        res1_normal = normal_vector_from_3_atoms(res1_atoms.positions[:3])
        res2_normal = normal_vector_from_3_atoms(res2_atoms.positions[:3])
        pi_pi_vector = res1_com - res2_com
        theta = angle_between_vectors(res1_normal, pi_pi_vector) - 90
        delta = angle_between_vectors(res2_normal, pi_pi_vector) - 90
        theta_corrected = min(abs(theta), abs(theta - 180))
        delta_corrected = min(abs(delta), abs(delta - 180))
        if theta_corrected <= 30 and delta_corrected <= 30:
            return None

        metadata = {}
        if self.detailed_classification:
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
        return com_dist, metadata


def aromatic_pair_allowed(chemistry1, chemistry2) -> bool:
    """Whether the protein-style aromatic detectors score this pair.

    Two nucleotides are left to the base-stacking detector. Ligand–nucleobase
    stacking is not detected yet.
    """
    if is_nucleic(chemistry1) and is_nucleic(chemistry2):
        return False
    if (is_ligand(chemistry1) and is_nucleic(chemistry2)) or (
        is_nucleic(chemistry1) and is_ligand(chemistry2)
    ):
        return False
    return True


def ring_part(chemistry) -> str:
    return "whole" if is_ligand(chemistry) else "sc"
