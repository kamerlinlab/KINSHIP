"""Hydrogen bond interaction detector."""

from typing import Optional, List, Tuple, Dict
import itertools, logging
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances
from scipy.spatial import cKDTree

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import InteractionDetector, Interaction, residue_atoms
from kinship.core.endpoints import Endpoint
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
    "WAT": ["O", "O1", "OW"],
    "SOL": ["O", "O1", "OW"],
    "TIP3": ["O", "O1", "OW"],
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
    "WAT": [{"O": ["H1", "H2"]}, {"O1": ["H1", "H2"]}, {"OW": ["H1", "H2"]}],
    "SOL": [{"O": ["HW1", "HW2"]}, {"O1": ["HW1", "HW2"]}, {"OW": ["HW1", "HW2"]}],
    "TIP3": [{"O": ["H1", "H2"]}, {"O1": ["H1", "H2"]}, {"OW": ["H1", "H2"]}],
}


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

        # Get donor-acceptor combinations for both directions
        res1_don_res2_acc, res2_don_res1_acc = self._prep_donor_acceptors(
            res1_name, res2_name
        )
        hbonds_found = []
 
        # Check res1 as donor, res2 as acceptor
        hbonds_found += self._identify_hbonds(
            donor_acceptor_combos=res1_don_res2_acc,
            donor_res_num=res1_num,
            acceptor_res_num=res2_num,
            universe=universe,
            donor_chain=chain1,
            acceptor_chain=chain2,
        )
        
        # Check res2 as donor, res1 as acceptor
        hbonds_found += self._identify_hbonds(
            donor_acceptor_combos=res2_don_res1_acc,
            donor_res_num=res2_num,
            acceptor_res_num=res1_num,
            universe=universe,
            donor_chain=chain2,
            acceptor_chain=chain1,
        )
        
        if not hbonds_found:
            return None
        # Convert to Interaction objects
        results = []
        seen = set()
        
        for donor_res_num, donor_atom, acceptor_res_num, acceptor_atom, dist in hbonds_found:
            # Determine main chain or side chain
            donor_part = "mc" if donor_atom == "N" else "sc"
            acceptor_part = "mc" if acceptor_atom in ["O", "OXT"] else "sc"
            
            # Ensure consistent ordering (lower residue first)
            if res1_num < res2_num:
                if donor_res_num == res1_num:
                    part1, part2 = donor_part, acceptor_part
                else:
                    part1, part2 = acceptor_part, donor_part
            else:
                if donor_res_num == res2_num:
                    part1, part2 = acceptor_part, donor_part
                else:
                    part1, part2 = donor_part, acceptor_part
            
            key = (res1_num, res2_num, part1, part2)
            if key in seen:
                continue
            seen.add(key)
            
            results.append(Interaction(
                Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
                Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
                InteractionType.HBOND,
                distance=dist,
            ))
        
        return results if results else None
    
    def _prep_donor_acceptors(
        self, res1_name: str, res2_name: str
    ) -> Tuple[List, List]:
        """Prepare donor-acceptor pairs for comparison."""
        # Start with main chain donors and acceptors
        res1_acceptors = ["O", "OXT"]
        res2_acceptors = ["O", "OXT"]
        res1_donors = [{"N": ["H"]}]
        res2_donors = [{"N": ["H"]}]
        
        # Add side chain donors and acceptors
        if res1_name in SC_HBOND_RES_ATOMS_ACCEPTOR:
            res1_acceptors += SC_HBOND_RES_ATOMS_ACCEPTOR[res1_name]
        if res1_name in SC_HBOND_RES_ATOMS_DONOR:
            res1_donors += SC_HBOND_RES_ATOMS_DONOR[res1_name]
        if res2_name in SC_HBOND_RES_ATOMS_ACCEPTOR:
            res2_acceptors += SC_HBOND_RES_ATOMS_ACCEPTOR[res2_name]
        if res2_name in SC_HBOND_RES_ATOMS_DONOR:
            res2_donors += SC_HBOND_RES_ATOMS_DONOR[res2_name]
        
        # Create all combinations
        res1_don_res2_acc = list(itertools.product(res1_donors, res2_acceptors))
        res2_don_res1_acc = list(itertools.product(res2_donors, res1_acceptors))
        
        return res1_don_res2_acc, res2_don_res1_acc
    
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
