"""Halogen bond detector."""

from typing import List, Optional

import numpy as np
from MDAnalysis import Universe

from kinship.contacts.detectors.base import (
    InteractionDetector,
    analysis_water_names,
    atom_part,
    bonded_heavy_atom,
    lone_pair_atoms,
    residue_atoms,
)
from kinship.contacts.geometry_utils import angle_between_vectors
from kinship.core.endpoints import Endpoint
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType


class HalogenBondDetector(InteractionDetector):
    """
    Detector for halogen bonds from a ligand C–X (X = Cl, Br, I) to a lone pair.

    The acceptor is an O, S, Se, or N without hydrogen on any residue (see
    ``lone_pair_atoms``), bonded to a heavy atom Y. Criteria follow PLIP
    (Salentin et al. 2015, after Auffinger et al. 2004): X···A within
    ``cutoff``, the C–X···A angle near 165°, and the X···A–Y angle near 120°,
    each within ``angle_tolerance``. Waters are not acceptors.

    Attributes:
        cutoff: Maximum halogen–acceptor distance (default: 4.0 Å).
        donor_angle: Ideal C–X···A angle (default: 165°).
        acceptor_angle: Ideal X···A–Y angle (default: 120°).
        angle_tolerance: Allowed deviation from each ideal angle (default: 30°).
    """

    def __init__(
        self,
        cutoff: float = 4.0,
        donor_angle: float = 165.0,
        acceptor_angle: float = 120.0,
        angle_tolerance: float = 30.0,
    ):
        self.cutoff = cutoff
        self.donor_angle = donor_angle
        self.acceptor_angle = acceptor_angle
        self.angle_tolerance = angle_tolerance

    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.HALOGEN_BOND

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
        """Detect halogen bonds between two residues, with either one the donor."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        donors1 = chemistry1.halogen_donors if chemistry1 is not None else ()
        donors2 = chemistry2.halogen_donors if chemistry2 is not None else ()
        if not donors1 and not donors2:
            return None

        # (part on residue 1, part on residue 2) -> (distance, metadata) of the closest bond.
        best = {}
        for donors, donor_side, acceptor_side, flipped in (
            (donors1, (res1_num, chain1), (res2_num, chain2, res2_name, chemistry2), False),
            (donors2, (res2_num, chain2), (res1_num, chain1, res1_name, chemistry1), True),
        ):
            for found in self._bonds(universe, donors, donor_side, acceptor_side):
                distance, acceptor_part, metadata = found
                parts = (acceptor_part, "whole") if flipped else ("whole", acceptor_part)
                if parts not in best or distance < best[parts][0]:
                    best[parts] = (distance, metadata)
        if not best:
            return None
        return [
            Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
                InteractionType.HALOGEN_BOND,
                distance=distance,
                metadata=metadata,
            )
            for (part1, part2), (distance, metadata) in best.items()
        ]

    def _bonds(self, universe, donors, donor_side, acceptor_side):
        """(distance, acceptor part, metadata) of each halogen bond from one residue's donors."""
        donor_num, donor_chain = donor_side
        acceptor_num, acceptor_chain, acceptor_name, acceptor_chemistry = acceptor_side
        if not donors or acceptor_name in analysis_water_names(universe):
            return []
        acceptors = lone_pair_atoms(universe, acceptor_num, acceptor_chain)
        if len(acceptors) == 0:
            return []
        found = []
        for halogen_name, carbon_name in donors:
            halogen = residue_atoms(universe, donor_num, donor_chain, f"name {halogen_name}")
            carbon = residue_atoms(universe, donor_num, donor_chain, f"name {carbon_name}")
            if len(halogen) == 0 or len(carbon) == 0:
                continue
            x, c = halogen.positions[0], carbon.positions[0]
            distances = np.linalg.norm(acceptors.positions - x, axis=1)
            for index in np.flatnonzero(distances <= self.cutoff):
                acceptor = acceptors[int(index)]
                partner = bonded_heavy_atom(universe, acceptor_num, acceptor_chain, acceptor)
                if partner is None:
                    continue
                a = acceptor.position
                donor_angle = angle_between_vectors(c - x, a - x)
                acceptor_angle = angle_between_vectors(x - a, partner.position - a)
                if abs(donor_angle - self.donor_angle) > self.angle_tolerance:
                    continue
                if abs(acceptor_angle - self.acceptor_angle) > self.angle_tolerance:
                    continue
                found.append((
                    float(distances[index]),
                    atom_part(acceptor_chemistry, acceptor.name),
                    {
                        "halogen": halogen_name,
                        "acceptor": acceptor.name,
                        "donor_angle": round(float(donor_angle), 1),
                        "acceptor_angle": round(float(acceptor_angle), 1),
                    },
                ))
        return found
