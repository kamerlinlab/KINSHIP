"""Metal coordination detector."""

from typing import List, Optional

import numpy as np
from MDAnalysis import Universe

from kinship.contacts.detectors.base import (
    InteractionDetector,
    atom_part,
    lone_pair_atoms,
    names_clause,
    residue_atoms,
)
from kinship.core.endpoints import Endpoint
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType


class MetalCoordinationDetector(InteractionDetector):
    """
    Detector for metal coordination by a named ligand's metal atom.

    A metal (a named ion such as Mg2+ or Zn2+, or a metal inside a larger
    ligand) coordinates an O, S, Se, or N without hydrogen (see
    ``lone_pair_atoms``) of a protein, nucleic-acid, ligand, or water residue
    within ``cutoff``. The cutoff is PLIP's (Salentin et al. 2015, after
    Harding 2001). Coordination geometry is not checked.

    Attributes:
        cutoff: Maximum metal–ligand atom distance (default: 3.0 Å).
    """

    def __init__(self, cutoff: float = 3.0):
        self.cutoff = cutoff

    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.METAL

    @property
    def default_cutoff(self) -> float:
        return 3.0

    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect coordination between two residues, with either one holding the metal."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        metals1 = chemistry1.metal_atoms if chemistry1 is not None else frozenset()
        metals2 = chemistry2.metal_atoms if chemistry2 is not None else frozenset()
        if not metals1 and not metals2:
            return None

        # (part on residue 1, part on residue 2) -> (distance, metadata) of the closest bond.
        best = {}
        for metals, metal_side, partner_side, flipped in (
            (metals1, (res1_num, chain1), (res2_num, chain2, chemistry2), False),
            (metals2, (res2_num, chain2), (res1_num, chain1, chemistry1), True),
        ):
            if not metals:
                continue
            partner_num, partner_chain, partner_chemistry = partner_side
            metal_atoms = residue_atoms(universe, *metal_side, names_clause(metals))
            partners = lone_pair_atoms(universe, partner_num, partner_chain)
            if len(metal_atoms) == 0 or len(partners) == 0:
                continue
            distances = np.linalg.norm(
                metal_atoms.positions[:, None, :] - partners.positions[None, :, :], axis=2
            )
            for metal_index, partner_index in zip(*np.nonzero(distances <= self.cutoff)):
                partner = partners[int(partner_index)]
                partner_part = atom_part(partner_chemistry, partner.name)
                parts = (partner_part, "whole") if flipped else ("whole", partner_part)
                distance = float(distances[metal_index, partner_index])
                if parts not in best or distance < best[parts][0]:
                    best[parts] = (
                        distance,
                        {"metal": metal_atoms[int(metal_index)].name, "partner": partner.name},
                    )
        if not best:
            return None
        return [
            Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
                InteractionType.METAL,
                distance=distance,
                metadata=metadata,
            )
            for (part1, part2), (distance, metadata) in best.items()
        ]
