"""Hydrogen bond interaction detector."""

from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict
import itertools, logging
from MDAnalysis import Universe
from MDAnalysis.analysis import distances
from scipy.spatial import cKDTree

from kinship.chemistry.registry import C_TERMINAL_OXYGENS, add_custom_atoms
from kinship.core.interaction_types import InteractionType
from kinship.contacts.detectors.base import (
    InteractionDetector,
    analysis_water_names,
    atom_part,
    is_nucleic,
    residue_atoms,
)
from kinship.core.interaction import Interaction
from kinship.core.endpoints import WATER_HYDROGEN_NAMES, WATER_OXYGEN_NAMES, Endpoint
from kinship.contacts.geometry_utils import angle_between_vectors
from kinship.contacts.hydrogen_utils import get_hydrogens_for_donor

logger = logging.getLogger(__name__)
# Side chain hydrogen bond donors and acceptors
SC_HBOND_RES_ATOMS_ACCEPTOR = {
    "ASN": ["OD1"],
    "ASP": ["OD1", "OD2"],
    "ASH": ["OD1", "OD2"],
    "ASPH": ["OD1", "OD2"],
    "AS4": ["OD1", "OD2"],
    "GLN": ["OE1"],
    "GLU": ["OE1", "OE2"],
    "GLH": ["OE1", "OE2"],
    "GLUH": ["OE1", "OE2"],
    "GL4": ["OE1", "OE2"],
    "HIE": ["ND1"],
    "HSE": ["ND1"],
    "HISB": ["ND1"],
    "HISE": ["ND1"],
    "HID": ["NE2"],
    "HSD": ["NE2"],
    "HISA": ["NE2"],
    "HISD": ["NE2"],
    "HIP": ["ND1", "NE2"],
    "HSP": ["ND1", "NE2"],
    "HISH": ["ND1", "NE2"],
    "HIS": ["ND1", "NE2"],
    "SER": ["OG"],
    "SEP": ["OG", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"],
    "THR": ["OG1"],
    "TPO": ["OG1", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"],
    "TYR": ["OH"],
    "PTR": ["OH", "OG", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"],
    "CYM": ["SG"],
    "CSP": ["SG", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"],
}

# Keys are the donor atom, values are lists of hydrogens belonging to that donor
# These are the standard names - the detector will fall back to distance-based
# detection if these aren't found
SC_HBOND_RES_ATOMS_DONOR = {
    "ASN": [{"ND2": ["HD21", "HD22"]}],
    "ARG": [{"NE": ["HE"]}, {"NH1": ["HH11", "HH12"]}, {"NH2": ["HH21", "HH22"]}],
    "ARN": [{"NE": ["HE"]}, {"NH1": ["HH11"]}, {"NH2": ["HH21", "HH22"]}],
    "GLN": [{"NE2": ["HE21", "HE22"]}],
    "SER": [{"OG": ["HG"]}],
    "THR": [{"OG1": ["HG1"]}],
    "TYR": [{"OH": ["HH"]}],
    "HIE": [{"NE2": ["HE2"]}],
    "HSE": [{"NE2": ["HE2"]}],
    "HISB": [{"NE2": ["HE2"]}],
    "HISE": [{"NE2": ["HE2"]}],
    "HID": [{"ND1": ["HD1"]}],
    "HSD": [{"ND1": ["HD1"]}],
    "HISA": [{"ND1": ["HD1"]}],
    "HISD": [{"ND1": ["HD1"]}],
    "HIP": [{"NE2": ["HE2"]}, {"ND1": ["HD1"]}],
    "HSP": [{"NE2": ["HE2"]}, {"ND1": ["HD1"]}],
    "HISH": [{"NE2": ["HE2"]}, {"ND1": ["HD1"]}],
    "HIS": [{"ND1": ["HD1"]}, {"NE2": ["HE2"]}],
    "LYS": [{"NZ": ["HZ1", "HZ2", "HZ3"]}],
    "LYSH": [{"NZ": ["HZ1", "HZ2", "HZ3"]}],
    "LYN": [{"NZ": ["HZ2", "HZ3"]}],
    "LYSN": [{"NZ": ["HZ1", "HZ2", "HZ3"]}],
    "TRP": [{"NE1": ["HE1"]}],
    "CYS": [{"SG": ["HG"]}],
    "CYSH": [{"SG": ["HG"]}],
    "ASH": [{"OD2": ["HD2"]}],
    "ASPH": [{"OD2": ["HD2"]}],
    "GLH": [{"OE2": ["HE2"]}],
    "GLUH": [{"OE2": ["HE2"]}],
}
add_custom_atoms(SC_HBOND_RES_ATOMS_ACCEPTOR, "hbond_acceptors", list)
add_custom_atoms(
    SC_HBOND_RES_ATOMS_DONOR,
    "hbond_donors",
    lambda donors: [{donor: list(hydrogens)} for donor, hydrogens in donors],
)

# A water (any name in the analysis's ``water_names``) donates and accepts
# through its oxygen. Absent hydrogen names fall back to the distance-based search.
_WATER_OXYGENS = WATER_OXYGEN_NAMES
_WATER_HYDROGENS = WATER_HYDROGEN_NAMES


@dataclass
class _HbondRoles:
    donors: List[Dict[str, List[str]]]
    acceptors: List[str]
    chemistry: Optional[object] = None

    def part(self, atom_name: str) -> str:
        return atom_part(self.chemistry, atom_name)


class HydrogenBondDetector(InteractionDetector):
    """
    Detector for hydrogen bond interactions.
    
    Uses geometric criteria based on donor-acceptor distance and
    donor-hydrogen-acceptor angle. A donor with no hydrogen atom is not
    a hydrogen bond.
    
    Attributes:
        cutoff: Maximum donor-acceptor distance (default: 3.5 Å).
        angle_ideal: Ideal D-H-A angle (default: 180°).
        angle_tolerance: Allowed deviation from ideal angle (default: 45°).
    """
    
    def __init__(
        self,
        cutoff: float = 3.5,
        angle_ideal: float = 180.0,
        angle_tolerance: float = 45.0,
    ):
        self.cutoff = cutoff
        self.angle_ideal = angle_ideal
        self.angle_tolerance = angle_tolerance
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.HBOND
    
    @property
    def default_cutoff(self) -> float:
        return 3.5
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect hydrogen bonds between two residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        roles1 = self._roles(universe, res1_num, chain1, res1_name)
        roles2 = self._roles(universe, res2_num, chain2, res2_name)
        # Between two nucleotides, base–base hydrogen bonds belong to the
        # base-pair detector; those involving the sugar (2'-hydroxyl, O4') or
        # backbone (phosphate, terminal hydroxyls) are found here.
        both_nucleic = is_nucleic(roles1.chemistry) and is_nucleic(roles2.chemistry)

        def combos(donor_roles, acceptor_roles):
            return [
                (donor, acceptor)
                for donor, acceptor in itertools.product(donor_roles.donors, acceptor_roles.acceptors)
                if not both_nucleic
                or donor_roles.part(next(iter(donor))) != "bs"
                or acceptor_roles.part(acceptor) != "bs"
            ]

        # (part on residue 1, part on residue 2, distance) for each direction.
        found = [
            (roles1.part(donor), roles2.part(acceptor), dist)
            for _, donor, _, acceptor, dist in self._identify_hbonds(
                donor_acceptor_combos=combos(roles1, roles2),
                donor_res_num=res1_num,
                acceptor_res_num=res2_num,
                universe=universe,
                donor_chain=chain1,
                acceptor_chain=chain2,
            )
        ] + [
            (roles1.part(acceptor), roles2.part(donor), dist)
            for _, donor, _, acceptor, dist in self._identify_hbonds(
                donor_acceptor_combos=combos(roles2, roles1),
                donor_res_num=res2_num,
                acceptor_res_num=res1_num,
                universe=universe,
                donor_chain=chain2,
                acceptor_chain=chain1,
            )
        ]
        if not found:
            return None
        results = []
        seen = set()
        for part1, part2, dist in found:
            if (part1, part2) in seen:
                continue
            seen.add((part1, part2))
            results.append(Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
                InteractionType.HBOND,
                distance=dist,
            ))
        return results

    def _roles(self, universe: Universe, res_num: int, chain: str, res_name: str) -> "_HbondRoles":
        """Donors (with hydrogen names), acceptors, and part labels of one residue."""
        if res_name in analysis_water_names(universe):
            return _HbondRoles(
                donors=[{oxygen: list(_WATER_HYDROGENS)} for oxygen in _WATER_OXYGENS],
                acceptors=list(_WATER_OXYGENS),
            )
        chemistry = self._chemistry(universe, res_num, chain, res_name)
        if chemistry is not None:
            return _HbondRoles(
                donors=[{donor: list(hydrogens)} for donor, hydrogens in chemistry.donor_hydrogens],
                acceptors=sorted(chemistry.acceptors),
                chemistry=chemistry,
            )
        return _HbondRoles(
            donors=[{"N": ["H"]}] + list(SC_HBOND_RES_ATOMS_DONOR.get(res_name, [])),
            acceptors=["O", *sorted(C_TERMINAL_OXYGENS)] + list(SC_HBOND_RES_ATOMS_ACCEPTOR.get(res_name, [])),
        )
    
    def _identify_hbonds(
        self,
        donor_acceptor_combos: List,
        donor_res_num: int,
        acceptor_res_num: int,
        universe: Universe,
        donor_chain: str = "",
        acceptor_chain: str = "",
    ) -> List[Tuple[int, str, int, str, float]]:
        """Identify hydrogen bonds from donor-acceptor combinations.
        
        This method first tries standard hydrogen names, then falls back to
        distance-based hydrogen detection for structures with non-standard naming.
        A donor with no hydrogen atom is skipped. The angle cannot be checked,
        and the donor-acceptor distance alone is not a hydrogen bond.
        """
        hbonds = []
        # Get donor residue name for hydrogen lookup
        donor_residue = residue_atoms(universe, donor_res_num, donor_chain).residues
        if len(donor_residue) == 0:
            return hbonds
        donor_res_name = donor_residue[0].resname
        
        for donor_combo, acceptor in donor_acceptor_combos:
            donor = list(donor_combo.keys())[0]
            standard_hydrogens = donor_combo[donor]
            
            # Select donor and acceptor atoms
            donor_atoms = residue_atoms(universe, donor_res_num, donor_chain, f"name {donor}")
            acceptor_atoms = residue_atoms(universe, acceptor_res_num, acceptor_chain, f"name {acceptor}")

            
            if len(donor_atoms) == 0 or len(acceptor_atoms) == 0:
                continue


            # Build KDTree for one residue
            tree = cKDTree(acceptor_atoms.positions)

            # Query nearest neighbor in res2 for each atom in res1

            #Sometimes KDTree is faster, but not necessarily here
            #d_a_dist, _ = tree.query(donor_atoms.positions, k=1)

        
            # Distance check
            d_a_dist = distances.distance_array(
                donor_atoms.positions, acceptor_atoms.positions
            )


            if d_a_dist.min() > self.cutoff:
                continue
            
            # Try to find hydrogens - first standard names, then distance-based
            hydrogens_to_check = []
            
            # Check standard names first
            for h_name in standard_hydrogens:
                h_atoms = residue_atoms(universe, donor_res_num, donor_chain, f"name {h_name}")
                if len(h_atoms) > 0:
                    hydrogens_to_check.append(h_name)
            
            # If no standard hydrogens found, use distance-based detection
            if not hydrogens_to_check:
                hydrogens_to_check = get_hydrogens_for_donor(
                    donor, donor_res_num, donor_res_name, universe, chain=donor_chain
                )

            # No hydrogen coordinates: the angle cannot be checked.
            if not hydrogens_to_check:
                continue
            
            # Check angle for each hydrogen
            for hydrogen in hydrogens_to_check:
                hydrogen_atoms = residue_atoms(
                    universe, donor_res_num, donor_chain, f"name {hydrogen}"
                )
                
                if len(hydrogen_atoms) == 0:
                    continue
                
                try:
                    dh_vector = donor_atoms.positions[0] - hydrogen_atoms.positions[0]
                    ha_vector = acceptor_atoms.positions[0] - hydrogen_atoms.positions[0]
                except IndexError:
                    continue
                
                dha_angle = angle_between_vectors(dh_vector, ha_vector)
                
                # Check if angle is within tolerance
                delta = min(
                    abs(dha_angle - self.angle_ideal),
                    abs(dha_angle - self.angle_ideal - 180)
                )
                
                if delta < self.angle_tolerance:
                    hbonds.append((
                        donor_res_num,
                        donor,
                        acceptor_res_num,
                        acceptor,
                        float(d_a_dist.min())
                    ))
                    break  # One hydrogen is enough for this donor-acceptor pair
        
        return hbonds
