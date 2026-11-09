"""Cation-pi interaction detector."""

from typing import Optional, List
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.chemistry.registry import add_custom_atoms
from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import InteractionDetector, Interaction, names_clause, residue_atoms
from kinship.contacts.detectors.pi_pi import aromatic_pair_allowed, ring_part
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
# Cations whose plane must be stacked on or T-shaped to the ring.
CAT_PI_RES_ATOMS_CATION_PLANE = {"ARG": CAT_PI_RES_ATOMS_CATION_COM}

# Aromatic ring atoms (same as pi-pi). A custom residue's entry is a tuple
# holding each of its rings.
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
add_custom_atoms(CAT_PI_RES_ATOMS_CATION, "cation_atom", str)
# A cation atom set by hand has no plane; like="ARG" keeps arginine's.
add_custom_atoms(CAT_PI_RES_ATOMS_CATION_PLANE, "cation_atom", lambda _atom: None)
add_custom_atoms(CAT_PI_RES_ATOMS_PI, "aromatic_rings", lambda rings: tuple(" ".join(ring) for ring in rings))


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
        """Detect cation-pi interaction between two residues.

        Either residue may hold the cation and the other the ring; the
        closest arrangement that meets the angle criteria is kept.
        """
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        if not aromatic_pair_allowed(chemistry1, chemistry2):
            return None

        best = None
        for cation_side, ring_side in (
            ((res1_num, chain1, res1_name, chemistry1), (res2_num, chain2, res2_name, chemistry2)),
            ((res2_num, chain2, res2_name, chemistry2), (res1_num, chain1, res1_name, chemistry1)),
        ):
            for cation, arg_plane in self._cations(universe, *cation_side):
                for ring in self._rings(universe, *ring_side):
                    candidate = self._evaluate(cation, ring, arg_plane)
                    if candidate is not None and (best is None or candidate[0] < best[0]):
                        best = candidate
        if best is None:
            return None
        cp_dist, metadata = best
        return [Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=ring_part(chemistry1)),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=ring_part(chemistry2)),
            InteractionType.CATION_PI,
            distance=cp_dist,
            metadata=metadata,
        )]

    @staticmethod
    def _cations(universe, res_num, chain, res_name, chemistry):
        """(cation position, ARG guanidinium plane atoms or None) for each cation of a residue."""
        if chemistry is not None:
            if not chemistry.positive_atoms:
                return []
            atoms = residue_atoms(universe, res_num, chain, names_clause(chemistry.positive_atoms))
            return [(atom.position, None) for atom in atoms]
        if res_name not in CAT_PI_RES_ATOMS_CATION:
            return []
        atom = residue_atoms(universe, res_num, chain, f"name {CAT_PI_RES_ATOMS_CATION[res_name]}")
        if len(atom) == 0:
            return []
        arg_plane = None
        if res_name in CAT_PI_RES_ATOMS_CATION_PLANE:
            arg_plane = residue_atoms(
                universe, res_num, chain, f"name {CAT_PI_RES_ATOMS_CATION_PLANE[res_name]}"
            )
            if len(arg_plane) < 3:
                return []
        return [(atom.positions[0], arg_plane)]

    @staticmethod
    def _rings(universe, res_num, chain, res_name, chemistry):
        """Atom groups of each aromatic ring of a residue."""
        if chemistry is not None:
            names = [" ".join(ring) for ring in chemistry.aromatic_rings]
        elif res_name in CAT_PI_RES_ATOMS_PI:
            entry = CAT_PI_RES_ATOMS_PI[res_name]
            names = [entry] if isinstance(entry, str) else list(entry)
        else:
            names = []
        rings = [residue_atoms(universe, res_num, chain, f"name {ring}") for ring in names]
        return [ring for ring in rings if len(ring) >= 3]

    def _evaluate(self, cation, ring, arg_plane):
        """(distance, metadata) when the cation sits over the ring, otherwise None."""
        pi_com = ring.center_of_mass()
        cp_dist = float(np.linalg.norm(pi_com - cation))
        if cp_dist > self.cutoff:
            return None

        arom_normal = normal_vector_from_3_atoms(ring.positions[:3])
        theta_1 = angle_between_vectors(arom_normal, pi_com - cation)
        delta_theta_1 = min(
            abs(theta_1 - self.THETA_1_IDEAL),
            abs(theta_1 - self.THETA_1_IDEAL - 180)
        )
        if delta_theta_1 > self.angle_tolerance:
            return None  # Cation not above/below the ring plane
        if arg_plane is None:
            return cp_dist, {}

        # For ARG, the guanidinium plane must be stacked on or T-shaped to the ring.
        theta_2 = angle_between_vectors(normal_vector_from_3_atoms(arg_plane.positions), arom_normal)
        delta_stacked = min(
            abs(theta_2 - self.THETA_2_STACKED_IDEAL),
            abs(theta_2 - self.THETA_2_STACKED_IDEAL - 180)
        )
        delta_tshaped = min(
            abs(theta_2 - self.THETA_2_TSHAPED_IDEAL),
            abs(theta_2 - self.THETA_2_TSHAPED_IDEAL - 180)
        )
        if delta_stacked <= self.angle_tolerance:
            return cp_dist, {"subtype": "stacked"}
        if delta_tshaped <= self.angle_tolerance:
            return cp_dist, {"subtype": "t_shaped"}
        return None  # Failed angle criteria
