"""Detailed nucleobase stacking detector."""

import numpy as np

from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.contacts.detectors.base import Interaction, InteractionDetector
from kinship.contacts.geometry_utils import normal_vector_from_3_atoms
from kinship.contacts.interaction_types import InteractionType


class BaseStackingDetector(InteractionDetector):
    default_cutoff = 5.5

    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.BASE_STACKING

    def detect(self, res1_num, res2_num, universe):
        first = universe.select_atoms(f"resid {res1_num}")
        second = universe.select_atoms(f"resid {res2_num}")
        if not len(first) or not len(second):
            return None
        first_chem = DEFAULT_CHEMISTRY.get(first.resnames[0])
        second_chem = DEFAULT_CHEMISTRY.get(second.resnames[0])
        if not first_chem or not second_chem or not first_chem.aromatic_rings or not second_chem.aromatic_rings:
            return None
        if first_chem.kind.value != "nucleic_acid" or second_chem.kind.value != "nucleic_acid":
            return None
        first_ring = first.select_atoms("name " + " ".join(first_chem.aromatic_rings[0]))
        second_ring = second.select_atoms("name " + " ".join(second_chem.aromatic_rings[0]))
        if len(first_ring) < 3 or len(second_ring) < 3:
            return None
        center1 = first_ring.positions.mean(axis=0)
        center2 = second_ring.positions.mean(axis=0)
        center_distance = float(np.linalg.norm(center1 - center2))
        if not 3.0 <= center_distance <= self.default_cutoff:
            return None
        normal1 = normal_vector_from_3_atoms(first_ring.positions[:3])
        normal2 = normal_vector_from_3_atoms(second_ring.positions[:3])
        angle = float(np.degrees(np.arccos(np.clip(abs(np.dot(normal1, normal2)), 0.0, 1.0))))
        if angle > 35.0:
            return None
        return [Interaction(
            res1_name=first.resnames[0],
            res1_num=int(res1_num),
            res2_name=second.resnames[0],
            res2_num=int(res2_num),
            interaction_type=self.interaction_type,
            res1_part="base",
            res2_part="base",
            distance=center_distance,
            metadata={"plane_angle": angle},
        )]
