"""Detailed nucleic-acid base-pair detector."""

import itertools

from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.contacts.detectors.base import InteractionDetector, chain_of_atoms, is_nucleic
from kinship.contacts.detectors.hbond import HydrogenBondDetector
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint

# Base pairs need this many base–base hydrogen bonds.
MIN_BASE_PAIR_HBONDS = 2


def _base_roles(chemistry):
    """Base donors (with hydrogen names) and acceptors; the sugar and backbone do not base-pair."""
    sugar_phosphate = chemistry.backbone_atoms | chemistry.sugar_atoms
    donors = [
        {donor: list(hydrogens)}
        for donor, hydrogens in chemistry.donor_hydrogens
        if donor not in sugar_phosphate
    ]
    acceptors = sorted(chemistry.acceptors - sugar_phosphate)
    return donors, acceptors


class BasePairDetector(InteractionDetector):
    """Two nucleotides whose bases share at least two hydrogen bonds.

    Each hydrogen bond needs a donor–acceptor distance of at most
    ``default_cutoff`` (4.0 Å) and a D–H···A angle of at least 120°, as in
    DSSR. These are looser than the hydrogen-bond detector (3.5 Å, 135°)
    because base pairs in simulations stretch beyond 3.5 Å. Stacked
    neighbors have no such hydrogen bonds, so they are not pairs.
    """

    default_cutoff = 4.0
    min_angle = 120.0

    def __init__(self):
        self._hbonds = HydrogenBondDetector(
            cutoff=self.default_cutoff, angle_tolerance=180.0 - self.min_angle
        )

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
        if not is_nucleic(first_chem) or not is_nucleic(second_chem):
            return None
        first_donors, first_acceptors = _base_roles(first_chem)
        second_donors, second_acceptors = _base_roles(second_chem)
        found = self._hbonds._identify_hbonds(
            list(itertools.product(first_donors, second_acceptors)),
            res1_num, res2_num, universe, donor_chain=chain1, acceptor_chain=chain2,
        ) + self._hbonds._identify_hbonds(
            list(itertools.product(second_donors, first_acceptors)),
            res2_num, res1_num, universe, donor_chain=chain2, acceptor_chain=chain1,
        )
        # Each donor bonds its closest acceptor; the looser tolerances would
        # otherwise also count the bifurcated alternatives (G N1 to C O2).
        closest = {}
        for hbond in found:
            donor = (hbond[0], hbond[1])
            if donor not in closest or hbond[4] < closest[donor][4]:
                closest[donor] = hbond
        hbonds = list(closest.values())
        if len(hbonds) < MIN_BASE_PAIR_HBONDS:
            return None
        return [Interaction(
            Endpoint.from_residue(
                first.resnames[0], int(res1_num), chain=chain1 or chain_of_atoms(first), part="bs"
            ),
            Endpoint.from_residue(
                second.resnames[0], int(res2_num), chain=chain2 or chain_of_atoms(second), part="bs"
            ),
            self.interaction_type,
            distance=min(distance for *_, distance in hbonds),
            metadata={
                "hbonds": len(hbonds),
                "atoms": sorted(f"{donor}-{acceptor}" for _, donor, _, acceptor, _ in hbonds),
            },
        )]
