"""Detailed nucleic-acid base-pair detector."""

import numpy as np
from MDAnalysis.lib.distances import distance_array

from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.contacts.detectors.base import InteractionDetector, chain_of_atoms
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint


def _base_polar_atoms(chemistry) -> list:
    """Base donors and acceptors; the sugar-phosphate backbone does not base-pair."""
    return sorted((chemistry.donors | chemistry.acceptors) - chemistry.backbone_atoms)


class BasePairDetector(InteractionDetector):
    default_cutoff = 3.5

    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.BASE_PAIR

    def detect(self, res1_num, res2_num, universe, chain1="", chain2=""):
        first = self._select_residue(universe, res1_num, chain1)
        second = self._select_residue(universe, res2_num, chain2)
        if not len(first) or not len(second):
            return None
        first_chem = DEFAULT_CHEMISTRY.get(first.resnames[0])
        second_chem = DEFAULT_CHEMISTRY.get(second.resnames[0])
        if not first_chem or not second_chem:
            return None
        if first_chem.kind.value != "nucleic_acid" or second_chem.kind.value != "nucleic_acid":
            return None
        first_atoms = first.select_atoms("name " + " ".join(_base_polar_atoms(first_chem)))
        second_atoms = second.select_atoms("name " + " ".join(_base_polar_atoms(second_chem)))
        if not len(first_atoms) or not len(second_atoms):
            return None
        distances = distance_array(first_atoms.positions, second_atoms.positions)
        contacts = int(np.sum(distances <= self.default_cutoff))
        if contacts < 2:
            return None
        return [Interaction(
            Endpoint.from_residue(
                first.resnames[0], int(res1_num), chain=chain1 or chain_of_atoms(first), part="base"
            ),
            Endpoint.from_residue(
                second.resnames[0], int(res2_num), chain=chain2 or chain_of_atoms(second), part="base"
            ),
            self.interaction_type,
            distance=float(np.min(distances)),
            metadata={"polar_contacts": contacts},
        )]
