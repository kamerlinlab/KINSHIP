"""
Tests for KINSHIP contact analysis module.

Tests all 6 interaction types with both binary and sigmoid scoring
using the 1XTS.pdb structure.
"""

import warnings

import pytest
import numpy as np
from pathlib import Path

# Import KINSHIP modules
from kinship.core.interaction_types import InteractionType
from kinship.contacts.scorers import BinaryScorer, SigmoidScorer, get_scorer
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.contacts.options import AnalysisOptions
from kinship.core.constants import DEFAULT_WATER_NAMES
from kinship.core.contact_result import ContactResult
from kinship.contacts.detectors import (
    SaltBridgeDetector,
    HydrogenBondDetector,
    HydrophobicDetector,
    PiPiDetector,
    CationPiDetector,
    VanDerWaalsDetector,
)
from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint, MoleculeKind

# Test data path
TEST_DATA_DIR = Path(__file__).parent
TEST_PDB = TEST_DATA_DIR / "1XTS.pdb"
TEST_PDB_WITH_H = TEST_DATA_DIR / "1XTS_with_H.pdb"


# ============================================================================
# InteractionType Tests
# ============================================================================

class TestInteractionType:
    """Tests for InteractionType enum."""
    
    def test_all_types(self):
        """Test that all 10 interaction types are defined."""
        all_types = InteractionType.all_types()
        assert len(all_types) == 10
        assert InteractionType.SALT_BRIDGE in all_types
        assert InteractionType.HBOND in all_types
        assert InteractionType.HYDROPHOBIC in all_types
        assert InteractionType.PI_PI in all_types
        assert InteractionType.CATION_PI in all_types
        assert InteractionType.HALOGEN_BOND in all_types
        assert InteractionType.METAL in all_types
        assert InteractionType.VDW in all_types
    
    def test_from_string_aliases(self):
        """Test string to enum conversion with aliases."""
        # Salt bridge aliases
        assert InteractionType.from_string("saltbr") == InteractionType.SALT_BRIDGE
        assert InteractionType.from_string("salt_bridge") == InteractionType.SALT_BRIDGE
        assert InteractionType.from_string("saltbridge") == InteractionType.SALT_BRIDGE
        
        # H-bond aliases
        assert InteractionType.from_string("hbond") == InteractionType.HBOND
        assert InteractionType.from_string("hydrogen_bond") == InteractionType.HBOND
        
        # Pi-pi aliases
        assert InteractionType.from_string("pipi") == InteractionType.PI_PI
        assert InteractionType.from_string("pi-pi") == InteractionType.PI_PI
        assert InteractionType.from_string("pi_pi") == InteractionType.PI_PI
        
        # Cation-pi aliases
        assert InteractionType.from_string("cationpi") == InteractionType.CATION_PI
        assert InteractionType.from_string("cation-pi") == InteractionType.CATION_PI

        # Halogen bond and metal coordination aliases
        assert InteractionType.from_string("halogen_bond") == InteractionType.HALOGEN_BOND
        assert InteractionType.from_string("xbond") == InteractionType.HALOGEN_BOND
        assert InteractionType.from_string("metal_coordination") == InteractionType.METAL
    
    def test_from_string_case_insensitive(self):
        """Test that string conversion is case-insensitive."""
        assert InteractionType.from_string("SALTBR") == InteractionType.SALT_BRIDGE
        assert InteractionType.from_string("HBond") == InteractionType.HBOND
        assert InteractionType.from_string("PiPi") == InteractionType.PI_PI
    
    def test_from_string_invalid(self):
        """Test that invalid strings raise ValueError."""
        with pytest.raises(ValueError):
            InteractionType.from_string("invalid_type")
    
    def test_to_string(self):
        """Test enum to string conversion."""
        assert InteractionType.SALT_BRIDGE.to_string() == "saltbridge"
        assert InteractionType.HBOND.to_string() == "hbond"
        assert InteractionType.HYDROPHOBIC.to_string() == "hydrophobic"
        assert InteractionType.PI_PI.to_string() == "pipi"
        assert InteractionType.CATION_PI.to_string() == "cationpi"
        assert InteractionType.HALOGEN_BOND.to_string() == "halogenbond"
        assert InteractionType.METAL.to_string() == "metal"
        assert InteractionType.VDW.to_string() == "vdw"


# ============================================================================
# Scorer Tests
# ============================================================================

class TestScorers:
    """Tests for scoring functions."""
    
    def test_binary_scorer_single_distance(self):
        """Test binary scorer with single distance."""
        scorer = BinaryScorer(cutoff=4.5)
        
        assert scorer.score(3.0) == 1.0
        assert scorer.score(4.5) == 1.0
        assert scorer.score(4.6) == 0.0
        assert scorer.score(10.0) == 0.0
    
    def test_binary_scorer_array(self):
        """Test binary scorer with distance array."""
        scorer = BinaryScorer(cutoff=4.5)
        
        # Min distance below cutoff
        distances = np.array([5.0, 6.0, 4.0, 7.0])
        assert scorer.score_array(distances) == 1.0
        
        # All distances above cutoff
        distances = np.array([5.0, 6.0, 7.0, 8.0])
        assert scorer.score_array(distances) == 0.0
        
        # Empty array
        assert scorer.score_array(np.array([])) == 0.0
    
    def test_sigmoid_scorer_single_distance(self):
        """Test sigmoid scorer with single distance."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0, cutoff=6.0)
        
        # Close contact (below midpoint)
        score_close = scorer.score(2.0)
        assert score_close > 0.9
        
        # At midpoint
        score_mid = scorer.score(4.0)
        assert 0.4 < score_mid < 0.6
        
        # Far (above cutoff)
        score_far = scorer.score(7.0)
        assert score_far == 0.0
    
    def test_sigmoid_scorer_array(self):
        """Test sigmoid scorer with distance array."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0, cutoff=6.0)
        
        distances = np.array([2.0, 3.0, 5.0, 7.0])
        total_score = scorer.score_array(distances)
        
        # Should sum scores for distances <= cutoff
        assert total_score > 0
        assert total_score < 3.0  # Max would be 3 if all were 0 distance
    
    def test_get_scorer_factory(self):
        """Test scorer factory function."""
        binary = get_scorer("binary", cutoff=5.0)
        assert isinstance(binary, BinaryScorer)
        assert binary.cutoff == 5.0
        
        sigmoid = get_scorer("sigmoid", midpoint=3.5)
        assert isinstance(sigmoid, SigmoidScorer)
        assert sigmoid.midpoint == 3.5
    
    def test_get_scorer_invalid(self):
        """Test that invalid scorer type raises error."""
        with pytest.raises(ValueError):
            get_scorer("invalid_scorer")


# ============================================================================
# Interaction Tests
# ============================================================================

class TestInteraction:
    """Tests for Interaction dataclass."""
    
    def test_to_string(self):
        """Test KIN-style string format."""
        interaction = Interaction(
                          Endpoint.from_residue('LYS', 10, part='sc'),
                          Endpoint.from_residue('ASP', 20, part='sc'),
                          InteractionType.SALT_BRIDGE,
                          distance=3.5,
                      )
        assert interaction.to_string() == "LYS10 ASP20 saltbridge sc-sc"
    
    def test_endpoint_numbers(self):
        """Residue numbers are read from endpoints."""
        interaction = Interaction(
            Endpoint.from_residue('ASP', 20, part='sc'),
            Endpoint.from_residue('LYS', 10, part='sc'),
            InteractionType.SALT_BRIDGE,
        )
        assert tuple(sorted((interaction.endpoint1.number, interaction.endpoint2.number))) == (10, 20)
    
    def test_equality(self):
        """Test interaction equality."""
        i1 = Interaction(
                 Endpoint.from_residue('ALA', 5, part='sc'),
                 Endpoint.from_residue('VAL', 10, part='sc'),
                 InteractionType.HYDROPHOBIC,
             )
        i2 = Interaction(
                 Endpoint.from_residue('ALA', 5, part='sc'),
                 Endpoint.from_residue('VAL', 10, part='sc'),
                 InteractionType.HYDROPHOBIC,
                 distance=5.0,
             )
        i3 = Interaction(
                 Endpoint.from_residue('ALA', 5, part='sc'),
                 Endpoint.from_residue('VAL', 10, part='sc'),
                 InteractionType.VDW,
             )
        
        assert i1 == i2
        assert i1 != i3


# ============================================================================
# Individual Detector Tests (using 1XTS.pdb)
# ============================================================================

@pytest.fixture
def universe():
    """Load the test PDB structure."""
    from MDAnalysis import Universe
    if not TEST_PDB.exists():
        pytest.skip(f"Test PDB file not found: {TEST_PDB}")
    return Universe(str(TEST_PDB))


@pytest.fixture
def universe_with_h():
    """Load the test PDB structure with hydrogens."""
    from MDAnalysis import Universe
    if not TEST_PDB_WITH_H.exists():
        pytest.skip(f"Test PDB file not found: {TEST_PDB_WITH_H}")
    return Universe(str(TEST_PDB_WITH_H))


MINI_PDB_WITH_WATER = """\
ATOM      1  N   ALA A   1      0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1      2.000   1.400   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      1.500   2.400   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1      2.000  -0.800   1.200  1.00  0.00           C
ATOM      6  N   ALA A   5      8.000   0.000   0.000  1.00  0.00           N
ATOM      7  CA  ALA A   5      9.500   0.000   0.000  1.00  0.00           C
ATOM      8  C   ALA A   5     10.000   1.400   0.000  1.00  0.00           C
ATOM      9  O   ALA A   5      9.500   2.400   0.000  1.00  0.00           O
ATOM     10  CB  ALA A   5     10.000  -0.800   1.200  1.00  0.00           C
HETATM   11  O   HOH A  10      4.000   0.500   0.000  1.00  0.00           O
ATOM     12  H   ALA A   1      0.000   0.000  20.000  1.00  0.00           H
END
"""


@pytest.fixture
def universe_with_water(tmp_path):
    """Tiny protein plus a nearby water for include_waters tests."""
    from MDAnalysis import Universe

    pdb_path = tmp_path / "mini_with_water.pdb"
    pdb_path.write_text(MINI_PDB_WITH_WATER)
    return Universe(str(pdb_path))


class TestSaltBridgeDetector:
    """Tests for salt bridge detection."""
    
    def test_detector_properties(self):
        """Test detector properties."""
        detector = SaltBridgeDetector()
        assert detector.interaction_type == InteractionType.SALT_BRIDGE
        assert detector.default_cutoff == 4.5
    
    def test_detect_with_structure(self, universe):
        """Test salt bridge detection on real structure."""
        detector = SaltBridgeDetector(cutoff=4.5)
        
        # Find all LYS and ASP/GLU residues
        lys_resids = universe.select_atoms("resname LYS").residues.resids
        asp_resids = universe.select_atoms("resname ASP").residues.resids
        glu_resids = universe.select_atoms("resname GLU").residues.resids
        arg_resids = universe.select_atoms("resname ARG").residues.resids
        
        positive_resids = list(lys_resids) + list(arg_resids)
        negative_resids = list(asp_resids) + list(glu_resids)
        
        # Test a few pairs
        salt_bridges_found = 0
        for pos_res in positive_resids[:5]:
            for neg_res in negative_resids[:5]:
                result = detector.detect(int(pos_res), int(neg_res), universe)
                if result:
                    salt_bridges_found += len(result)
                    assert all(i.interaction_type == InteractionType.SALT_BRIDGE for i in result)
        
        # We expect at least one salt bridge in a typical protein
        print(f"Salt bridges found: {salt_bridges_found}")


class TestHydrogenBondDetector:
    """Tests for hydrogen bond detection."""
    
    def test_detector_properties(self):
        """Test detector properties."""
        detector = HydrogenBondDetector()
        assert detector.interaction_type == InteractionType.HBOND
        assert detector.default_cutoff == 3.5
    
    def test_detect_with_structure(self, universe):
        """Test H-bond detection on real structure.

        Structures without hydrogen atoms are classified from the
        donor-acceptor distance. The test verifies the detector runs
        without error.
        """
        detector = HydrogenBondDetector()
        
        # Test a few adjacent residue pairs (likely to have backbone H-bonds)
        hbonds_found = 0
        resids = universe.residues.resids
        
        for i in range(min(20, len(resids) - 4)):
            res1, res2 = int(resids[i]), int(resids[i + 4])
            result = detector.detect(res1, res2, universe)
            if result:
                hbonds_found += len(result)
                for hb in result:
                    assert hb.interaction_type == InteractionType.HBOND
        
        print(f"Hydrogen bonds found: {hbonds_found}")
    
    def test_detect_with_nonstandard_hydrogens(self, universe_with_h):
        """Test H-bond detection with non-standard hydrogen naming.
        
        The 1XTS_with_H.pdb file has hydrogens named H01, H02, etc.
        instead of standard names. The detector should use distance-based
        hydrogen detection to find them.
        """
        detector = HydrogenBondDetector()
        
        # Test i to i+4 pairs (alpha helix pattern)
        hbonds_found = 0
        resids = universe_with_h.residues.resids
        
        for i in range(min(30, len(resids) - 4)):
            res1, res2 = int(resids[i]), int(resids[i + 4])
            result = detector.detect(res1, res2, universe_with_h)
            if result:
                hbonds_found += len(result)
                for hb in result:
                    assert hb.interaction_type == InteractionType.HBOND
        
        print(f"Hydrogen bonds found with non-standard naming: {hbonds_found}")
        # Should find H-bonds using distance-based hydrogen detection
        assert hbonds_found > 0, "Should detect H-bonds with non-standard hydrogen naming"

    def test_donor_without_hydrogen_is_not_an_hbond(self, tmp_path):
        """A close donor and acceptor is not an H-bond when the donor has no hydrogen."""
        from MDAnalysis import Universe

        pdb_path = tmp_path / "no_h.pdb"
        pdb_path.write_text(
            "ATOM      1  N   ALA A   1       0.000   5.000   0.000  1.00  0.00           N\n"
            "ATOM      2  CA  ALA A   1       1.500   5.000   0.000  1.00  0.00           C\n"
            "ATOM      3  C   ALA A   1      -0.500   1.200   0.000  1.00  0.00           C\n"
            "ATOM      4  O   ALA A   1       0.000   0.000   0.000  1.00  0.00           O\n"
            "ATOM      5  N   ALA A   5       2.800   0.000   0.000  1.00  0.00           N\n"
            "ATOM      6  CA  ALA A   5       4.300   0.000   0.000  1.00  0.00           C\n"
            "ATOM      7  C   ALA A   5       5.000   1.200   0.000  1.00  0.00           C\n"
            "ATOM      8  O   ALA A   5       5.500   2.200   0.000  1.00  0.00           O\n"
            "END\n"
        )
        result = HydrogenBondDetector().detect(1, 5, Universe(str(pdb_path)), chain1="A", chain2="A")
        assert result is None

    def test_bad_hydrogen_angle_is_not_an_hbond(self, tmp_path):
        """A hydrogen that fails the angle check is not rescued by distance."""
        from MDAnalysis import Universe

        pdb_path = tmp_path / "bad_angle.pdb"
        pdb_path.write_text(
            "ATOM      1  N   ALA A   1       0.000   5.000   0.000  1.00  0.00           N\n"
            "ATOM      2  CA  ALA A   1       1.500   5.000   0.000  1.00  0.00           C\n"
            "ATOM      3  C   ALA A   1      -0.500   1.200   0.000  1.00  0.00           C\n"
            "ATOM      4  O   ALA A   1       0.000   0.000   0.000  1.00  0.00           O\n"
            "ATOM      5  N   ALA A   5       2.800   0.000   0.000  1.00  0.00           N\n"
            "ATOM      6  H   ALA A   5       2.800   1.000   0.000  1.00  0.00           H\n"
            "ATOM      7  CA  ALA A   5       4.300   0.000   0.000  1.00  0.00           C\n"
            "ATOM      8  C   ALA A   5       5.000   1.200   0.000  1.00  0.00           C\n"
            "ATOM      9  O   ALA A   5       5.500   2.200   0.000  1.00  0.00           O\n"
            "END\n"
        )
        result = HydrogenBondDetector().detect(1, 5, Universe(str(pdb_path)), chain1="A", chain2="A")
        assert result is None


class TestHydrophobicDetector:
    """Tests for hydrophobic interaction detection."""
    
    def test_detector_properties(self):
        """Test detector properties."""
        detector = HydrophobicDetector()
        assert detector.interaction_type == InteractionType.HYDROPHOBIC
        assert detector.default_cutoff == 4.0
    
    def test_detect_with_structure(self, universe):
        """Test hydrophobic detection on real structure."""
        detector = HydrophobicDetector()
        
        # Find hydrophobic residues
        hydro_resids = universe.select_atoms(
            "resname ALA VAL LEU ILE PRO TRP PHE MET"
        ).residues.resids
        
        hydrophobic_found = 0
        for i in range(min(10, len(hydro_resids))):
            for j in range(i + 1, min(15, len(hydro_resids))):
                res1, res2 = int(hydro_resids[i]), int(hydro_resids[j])
                if abs(res2 - res1) < 3:
                    continue
                result = detector.detect(res1, res2, universe)
                if result:
                    hydrophobic_found += len(result)
                    assert all(i.interaction_type == InteractionType.HYDROPHOBIC for i in result)
        
        print(f"Hydrophobic interactions found: {hydrophobic_found}")


class TestPiPiDetector:
    """Tests for pi-pi stacking detection."""
    
    def test_detector_properties(self):
        """Test detector properties."""
        detector = PiPiDetector()
        assert detector.interaction_type == InteractionType.PI_PI
        assert detector.default_cutoff == 7.2
    
    def test_tryptophan_six_membered_ring_stacks(self, tmp_path):
        """A stack on tryptophan's six-membered ring counts when the five-membered ring is far."""
        from MDAnalysis import Universe

        pdb_path = tmp_path / "trp_phe.pdb"
        pdb_path.write_text(
            "ATOM      1  CG  PHE A  10       0.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      2  CE1 PHE A  10       1.400   1.200   0.000  1.00  0.00           C\n"
            "ATOM      3  CE2 PHE A  10      -1.400   1.200   0.000  1.00  0.00           C\n"
            "ATOM      4  CG  TRP A  20       0.000   0.000  20.000  1.00  0.00           C\n"
            "ATOM      5  NE1 TRP A  20      -1.400   1.200  20.000  1.00  0.00           N\n"
            "ATOM      6  CD2 TRP A  20       0.000   0.000   3.500  1.00  0.00           C\n"
            "ATOM      7  CZ2 TRP A  20       1.400   1.200   3.500  1.00  0.00           C\n"
            "ATOM      8  CE3 TRP A  20      -1.400   1.200   3.500  1.00  0.00           C\n"
            "END\n"
        )
        result = PiPiDetector().detect(10, 20, Universe(str(pdb_path)), chain1="A", chain2="A")
        assert result is not None
        assert result[0].interaction_type == InteractionType.PI_PI
        assert result[0].distance < 7.2

    def test_detect_with_structure(self, universe):
        """Test pi-pi detection on real structure."""
        detector = PiPiDetector(detailed_classification=True)
        
        # Find aromatic residues
        aromatic_resids = universe.select_atoms(
            "resname TYR PHE TRP HIS HIE HID"
        ).residues.resids
        
        pipi_found = 0
        for i in range(len(aromatic_resids)):
            for j in range(i + 1, len(aromatic_resids)):
                res1, res2 = int(aromatic_resids[i]), int(aromatic_resids[j])
                if abs(res2 - res1) < 3:
                    continue
                result = detector.detect(res1, res2, universe)
                if result:
                    pipi_found += len(result)
                    for pp in result:
                        assert pp.interaction_type == InteractionType.PI_PI
                        # Check detailed classification metadata
                        if "subtype" in pp.metadata:
                            assert pp.metadata["subtype"] in [
                                "t_shaped", "stacked_face_to_face", 
                                "stacked_offset", "intermediate"
                            ]
        
        print(f"Pi-pi interactions found: {pipi_found}")


class TestCationPiDetector:
    """Tests for cation-pi detection."""
    
    def test_detector_properties(self):
        """Test detector properties."""
        detector = CationPiDetector()
        assert detector.interaction_type == InteractionType.CATION_PI
        assert detector.default_cutoff == 6.0
    
    def test_detect_with_structure(self, universe):
        """Test cation-pi detection on real structure."""
        detector = CationPiDetector()
        
        # Find cationic and aromatic residues
        cation_resids = universe.select_atoms("resname LYS ARG").residues.resids
        aromatic_resids = universe.select_atoms(
            "resname TYR PHE TRP HIS HIE HID"
        ).residues.resids
        
        cationpi_found = 0
        for cat_res in cation_resids:
            for arom_res in aromatic_resids:
                res1, res2 = int(cat_res), int(arom_res)
                if abs(res2 - res1) < 3:
                    continue
                result = detector.detect(res1, res2, universe)
                if result:
                    cationpi_found += len(result)
                    assert all(i.interaction_type == InteractionType.CATION_PI for i in result)
        
        print(f"Cation-pi interactions found: {cationpi_found}")


class TestVanDerWaalsDetector:
    """Tests for VdW detection."""
    
    def test_detector_properties(self):
        """Test detector properties."""
        detector = VanDerWaalsDetector()
        assert detector.interaction_type == InteractionType.VDW
        assert detector.default_cutoff == 4.5
    
    def test_detect_with_structure(self, universe):
        """Test VdW detection on real structure."""
        detector = VanDerWaalsDetector()
        
        # Pick some random residue pairs
        resids = universe.residues.resids
        vdw_found = 0
        
        for i in range(0, min(30, len(resids)), 3):
            for j in range(i + 4, min(40, len(resids)), 3):
                res1, res2 = int(resids[i]), int(resids[j])
                result = detector.detect(res1, res2, universe)
                if result:
                    vdw_found += len(result)
                    for vdw in result:
                        assert vdw.interaction_type == InteractionType.VDW
                        assert vdw.endpoint1.part in ["mc", "sc", "wc"]
                        assert vdw.endpoint2.part in ["mc", "sc", "wc"]
        
        print(f"VdW interactions found: {vdw_found}")
        assert vdw_found > 0

    def test_c_terminal_oxt_is_main_chain(self):
        """A contact through the C-terminal OXT alone is main chain, not whole residue."""
        from io import StringIO

        from MDAnalysis import Universe

        # ALA 1's CB is 3.5 Å from ALA 9's OXT; every other atom pair is beyond 4.5 Å.
        atoms = [
            ("N", 1, (0.0, 0.0, 0.0)),
            ("CA", 1, (1.5, 0.0, 0.0)),
            ("C", 1, (2.0, 1.4, 0.0)),
            ("O", 1, (1.5, 2.4, 0.0)),
            ("CB", 1, (26.7, 1.6, 0.0)),
            ("N", 9, (20.0, 0.0, 0.0)),
            ("CA", 9, (21.5, 0.0, 0.0)),
            ("C", 9, (22.0, 1.4, 0.0)),
            ("O", 9, (21.5, 2.4, 0.0)),
            ("OXT", 9, (23.2, 1.6, 0.0)),
            ("CB", 9, (22.0, -0.8, 1.2)),
        ]
        lines = "".join(
            f"ATOM  {index:5d}  {name:<3s} ALA A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name[0]}\n"
            for index, (name, resid, (x, y, z)) in enumerate(atoms, start=1)
        )
        universe = Universe(StringIO(lines + "END\n"), format="PDB")
        (contact,) = VanDerWaalsDetector().detect(1, 9, universe)
        assert (contact.endpoint1.part, contact.endpoint2.part) == ("sc", "mc")


# ============================================================================
# ContactAnalyzer Integration Tests
# ============================================================================

class TestContactAnalyzer:
    """Integration tests for ContactAnalyzer."""
    
    def test_analyze_requires_hydrogens(self, tmp_path):
        """A structure with no hydrogen atoms is rejected before contact detection."""
        pdb = tmp_path / "no_hydrogens.pdb"
        pdb.write_text(
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
            "ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00  0.00           C\n"
            "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00  0.00           C\n"
            "ATOM      4  O   ALA A   1       1.500   2.400   0.000  1.00  0.00           O\n"
            "END\n"
        )
        with pytest.raises(ValueError, match="Add hydrogens"):
            ContactAnalyzer().analyze(str(pdb))

    def test_analyzer_initialization(self):
        """Test analyzer initialization with different options."""
        # Default (binary scoring, all types)
        analyzer = ContactAnalyzer()
        assert isinstance(analyzer.scorer, BinaryScorer)
        assert len(analyzer.interaction_types) == 10
        assert len(analyzer.detectors) == 10
        
        # Sigmoid scoring
        analyzer = ContactAnalyzer(scoring="sigmoid")
        assert isinstance(analyzer.scorer, SigmoidScorer)
        
        # Specific interaction types
        analyzer = ContactAnalyzer(
            interaction_types=[InteractionType.SALT_BRIDGE, InteractionType.HBOND]
        )
        assert len(analyzer.interaction_types) == 2
        assert len(analyzer.detectors) == 2
    
    def test_analyze_pdb_binary(self, universe):
        """Test analyzing PDB with binary scoring."""
        analyzer = ContactAnalyzer(scoring="binary")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        assert isinstance(result, ContactResult)
        assert result.scoring_type == "binary"
        assert result.n_interactions > 0
        assert result.n_frames == 1
        assert result.scores is None  # Single frame, no score matrix
        
        print(f"Total interactions found: {result.n_interactions}")
        
        # Check interaction type distribution
        type_counts = {}
        for interaction in result.interactions:
            t = interaction.interaction_type
            type_counts[t] = type_counts.get(t, 0) + 1
        
        print("Interactions by type:")
        for t, count in type_counts.items():
            print(f"  {t.to_string()}: {count}")
    
    def test_analyze_pdb_sigmoid(self, universe):
        """Test analyzing PDB with sigmoid scoring."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        assert isinstance(result, ContactResult)
        assert result.scoring_type == "sigmoid"
        assert result.n_interactions > 0
    
    def test_analyze_specific_types(self, universe):
        """Test analyzing with specific interaction types only."""
        analyzer = ContactAnalyzer(
            interaction_types=[InteractionType.SALT_BRIDGE, InteractionType.HBOND]
        )
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Should only find salt bridges and H-bonds
        for interaction in result.interactions:
            assert interaction.interaction_type in [
                InteractionType.SALT_BRIDGE,
                InteractionType.HBOND,
            ]
    
    def test_analyze_residue_range(self, universe):
        """Test analyzing specific residue range."""
        analyzer = ContactAnalyzer()
        
        # Get actual residue range from structure
        resids = universe.residues.resids
        first_res = int(resids[0])
        last_res = int(resids[min(50, len(resids) - 1)])
        
        result = analyzer.analyze(
            str(TEST_PDB_WITH_H),
            first_res=first_res,
            last_res=last_res,
        )
        
        # All interactions should be within the specified range
        for interaction in result.interactions:
            assert first_res <= interaction.endpoint1.number <= last_res
            assert first_res <= interaction.endpoint2.number <= last_res

    def test_detailed_analysis_honors_include_waters(self, universe_with_water):
        """Detailed detectors must omit water pairs unless waters were requested."""
        analyzer = ContactAnalyzer()
        universe = universe_with_water

        def candidates(include_waters):
            waters = AnalysisOptions(include_waters=include_waters).water_heavy_selection(universe)
            atoms = analyzer._candidate_atoms(universe, 1, 10, water_selection=waters)
            pairs = analyzer._get_candidate_pairs(
                universe, atoms, water_names=DEFAULT_WATER_NAMES, include_waters=include_waters
            )
            return atoms, pairs

        excluded, without_waters = candidates(False)
        assert without_waters
        assert all(label != "WAT" for *_, label in without_waters)

        included, with_waters = candidates(True)
        assert any(label == "WAT" for *_, label in with_waters)

        water_resids = set(universe.select_atoms("resname HOH").residues.resids)
        assert water_resids
        assert water_resids.isdisjoint(excluded.resids)
        assert water_resids.issubset(included.resids)

    def test_water_contacts_only_keeps_water_solute_pairs(self, tmp_path):
        from MDAnalysis import Universe

        pdb = tmp_path / "water_solute.pdb"
        pdb.write_text(
            "ATOM      1  CA  ALA A   1      0.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      2  O   ALA A   1      1.200   1.200   0.000  1.00  0.00           O\n"
            "ATOM      3  C4' DA  A   2      4.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      4  O2  DA  A   2      3.200   1.200   0.000  1.00  0.00           O\n"
            "HETATM    5  N1  LIG A   3      0.000   4.000   0.000  1.00  0.00           N\n"
            "HETATM    6  O   HOH A  10      2.000   2.000   0.000  1.00  0.00           O\n"
            "END\n"
        )
        from kinship.contacts.selections import LigandSpec

        universe = Universe(str(pdb))
        analyzer = ContactAnalyzer()
        ligand = LigandSpec.parse(["LIG"]).clause
        waters = AnalysisOptions(include_waters=True, water_shell_radius=None).water_heavy_selection(universe)
        candidates = analyzer._candidate_atoms(
            universe, 1, 10, ligand_selection=ligand, water_selection=waters,
        )
        pairs = analyzer._get_candidate_pairs(
            universe,
            candidates,
            water_names=DEFAULT_WATER_NAMES,
            include_waters=True,
            water_contacts_only=True,
        )
        labels = {(res1, res2, label) for res1, _, res2, _, label in pairs}
        assert (1, 10, "WAT") in labels or (10, 1, "WAT") in labels
        assert (2, 10, "WAT") in labels or (10, 2, "WAT") in labels
        assert (3, 10, "WAT") in labels or (10, 3, "WAT") in labels
        assert all(label == "WAT" for *_, label in pairs)
        assert not any(label == "PROT" for *_, label in pairs)

        def partners(ligand_selection):
            found = analyzer._detect_all_water_contacts(
                universe, waters, ligand_selection=ligand_selection,
            )
            return {
                interaction.endpoint1.number if not interaction.endpoint1.is_water
                else interaction.endpoint2.number
                for interaction in found
            }

        assert partners(ligand) == {1, 2, 3}
        # An unnamed ligand is not a water partner.
        assert partners(None) == {1, 2}

    def test_detailed_trajectory_excludes_water_endpoints(self, universe_with_water):
        """Multi-frame detailed analysis must honor include_waters=False."""
        from MDAnalysis.coordinates.memory import MemoryReader

        universe = universe_with_water
        universe.load_new(
            np.stack([universe.atoms.positions, universe.atoms.positions]),
            format=MemoryReader,
        )
        analyzer = ContactAnalyzer(interaction_types=[InteractionType.HBOND])

        def fail_if_called(*args, **kwargs):
            raise AssertionError("water detector should not run when include_waters=False")

        analyzer._detect_water_interactions = fail_if_called
        result = analyzer._analyze_universe(
            universe,
            "mini_with_water.pdb",
            fast=False,
            include_waters=False,
        )
        assert not any(
            interaction.endpoint1.is_water or interaction.endpoint2.is_water
            for interaction in result.interactions
        )

    def test_detailed_trajectory_detects_waters_when_requested(self, universe_with_water):
        """include_waters=True finds water contacts even when waters have no hydrogens."""
        from MDAnalysis.coordinates.memory import MemoryReader

        universe = universe_with_water
        assert len(universe.select_atoms("resname HOH WAT and name H*")) == 0
        universe.load_new(
            np.stack([universe.atoms.positions, universe.atoms.positions]),
            format=MemoryReader,
        )
        analyzer = ContactAnalyzer(interaction_types=[InteractionType.HBOND])
        result = analyzer._analyze_universe(
            universe,
            "mini_with_water.pdb",
            fast=False,
            include_waters=True,
        )
        assert any(
            interaction.endpoint1.is_water or interaction.endpoint2.is_water
            for interaction in result.interactions
        )

    def test_detailed_trajectory_n_jobs_matches_sequential(self, universe_with_water):
        """n_jobs>1 must keep default sequential results for in-memory trajectories."""
        from MDAnalysis.coordinates.memory import MemoryReader

        universe = universe_with_water
        universe.load_new(
            np.stack([universe.atoms.positions, universe.atoms.positions]),
            format=MemoryReader,
        )
        analyzer = ContactAnalyzer(interaction_types=[InteractionType.HBOND])
        sequential = analyzer._analyze_universe(
            universe, "mini_with_water.pdb", fast=False, include_waters=False,
            n_jobs=1,
        )
        parallel = analyzer._analyze_universe(
            universe, "mini_with_water.pdb", fast=False, include_waters=False,
            n_jobs=2,
        )
        assert sequential.metadata["n_jobs"] == 1
        assert parallel.metadata["n_jobs"] == 2
        assert {item.key for item in sequential.interactions} == {
            item.key for item in parallel.interactions
        }

    def test_fast_trajectory_n_jobs_matches_sequential(self, tmp_path):
        """On-disk fast trajectories must match for n_jobs=1 and n_jobs=2."""
        from MDAnalysis import Universe

        pqr_path, dcd_path = _mini_charged_trajectory(tmp_path)

        def loaded():
            return Universe(str(pqr_path), str(dcd_path))

        analyzer = ContactAnalyzer(scoring="binary")
        sequential = analyzer._analyze_universe(
            loaded(),
            str(pqr_path),
            fast=True,
            include_waters=False,
            n_jobs=1,
            trajectory=str(dcd_path),
        )
        parallel = analyzer._analyze_universe(
            loaded(),
            str(pqr_path),
            fast=True,
            include_waters=False,
            n_jobs=2,
            trajectory=str(dcd_path),
        )
        assert sequential.metadata["n_jobs"] == 1
        assert parallel.metadata["n_jobs"] == 2
        assert sequential.metadata["method"] == "fast"
        assert {item.key for item in sequential.interactions} == {
            item.key for item in parallel.interactions
        }
        if not sequential.scores.empty:
            np.testing.assert_allclose(
                sequential.scores.to_numpy(dtype=float),
                parallel.scores[sequential.scores.columns].to_numpy(dtype=float),
                rtol=1e-6,
                atol=1e-6,
            )

    def test_n_jobs_after_changing_directory(self, tmp_path, monkeypatch):
        """Reused workers keep their start directory; relative paths must still resolve."""
        import shutil

        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        _mini_charged_trajectory(first)
        shutil.copytree(first, second)
        analyzer = ContactAnalyzer(scoring="binary")

        monkeypatch.chdir(first)
        expected = analyzer.analyze("mini_fast.pqr", "mini_fast.dcd", n_jobs=2)
        monkeypatch.chdir(second)
        shutil.rmtree(first)
        result = analyzer.analyze("mini_fast.pqr", "mini_fast.dcd", n_jobs=2)

        assert result.metadata["n_jobs"] == 2
        assert {item.key for item in result.interactions} == {
            item.key for item in expected.interactions
        }

    def test_parallel_runs_name_each_stage(self, tmp_path, monkeypatch, capsys):
        """Each parallel stage says what it is doing when its workers start."""
        _mini_charged_trajectory(tmp_path)
        monkeypatch.chdir(tmp_path)
        analyzer = ContactAnalyzer(scoring="binary")

        analyzer.analyze("mini_fast.pqr", "mini_fast.dcd", n_jobs=2)
        fast = capsys.readouterr().out
        assert "Finding hydrogen bonds: " in fast
        assert "Scoring contacts: " in fast
        assert fast.index("Analyzing contacts across") < fast.index("Finding hydrogen bonds")

        analyzer.analyze("mini_fast.pqr", "mini_fast.dcd", n_jobs=2, fast=False)
        assert "Detecting contacts: " in capsys.readouterr().out

    def test_fast_chain_prep_writes_pqr_and_keeps_charges(self, tmp_path):
        """prmtop-style charges must survive chain assignment via a prepped PQR."""
        from MDAnalysis import Universe, Writer
        from kinship.preparation.prep_topology import universe_has_charges

        pdb_path = tmp_path / "blank_chain.pdb"
        dcd_path = tmp_path / "blank_chain.dcd"
        pdb_path.write_text(MINI_PDB_WITH_WATER.replace(" ALA A", " ALA ").replace(" HOH A", " HOH "))
        universe = Universe(str(pdb_path))
        universe.add_TopologyAttr("charges", np.zeros(universe.atoms.n_atoms))
        with Writer(str(dcd_path), n_atoms=universe.atoms.n_atoms) as writer:
            writer.write(universe.atoms)
            writer.write(universe.atoms)

        loaded = Universe(str(pdb_path), str(dcd_path))
        loaded.add_TopologyAttr("charges", np.ones(loaded.atoms.n_atoms))
        assert universe_has_charges(loaded)

        analyzer = ContactAnalyzer(scoring="binary")
        result = analyzer._analyze_universe(
            loaded,
            str(pdb_path),
            fast=True,
            include_waters=False,
            n_jobs=1,
            trajectory=str(dcd_path),
        )
        prepped = Path(result.metadata["prepped_pdb"])
        assert prepped.suffix == ".pqr"
        assert prepped.exists()
        reloaded = Universe(str(prepped), str(dcd_path))
        assert universe_has_charges(reloaded)
        assert result.metadata.get("method") == "fast"

    def test_chain_prep_keeps_a_list_of_trajectories(self, tmp_path):
        """A topology without chains (e.g. .gro) with several trajectory files reads them all."""
        from MDAnalysis import Universe, Writer

        pdb_path = tmp_path / "blank_chain.pdb"
        pdb_path.write_text(MINI_PDB_WITH_WATER.replace(" ALA A", " ALA ").replace(" HOH A", " HOH "))
        universe = Universe(str(pdb_path))
        runs = []
        for run in range(2):
            dcd_path = tmp_path / f"run_{run}.dcd"
            with Writer(str(dcd_path), n_atoms=universe.atoms.n_atoms) as writer:
                for _ in range(3):
                    writer.write(universe.atoms)
            runs.append(str(dcd_path))

        loaded = Universe(str(pdb_path), runs)
        loaded.add_TopologyAttr("charges", np.ones(loaded.atoms.n_atoms))
        result = ContactAnalyzer(scoring="binary")._analyze_universe(
            loaded,
            str(pdb_path),
            fast=True,
            include_waters=False,
            n_jobs=1,
            trajectory=runs,
        )

        assert "prepped_pdb" in result.metadata
        assert result.metadata["n_frames"] == 6

    def test_result_to_dataframe(self, universe):
        """Test converting results to DataFrame."""
        analyzer = ContactAnalyzer()
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        df = result.to_dataframe()
        
        assert len(df) == result.n_interactions
        assert "res1_name" in df.columns
        assert "res2_name" in df.columns
        assert "interaction_type" in df.columns
        assert "distance" in df.columns
        assert "occupancy" in df.columns
        
        print(df.head(10))
    
    def test_result_filter_by_type(self, universe):
        """Test filtering results by interaction type."""
        analyzer = ContactAnalyzer()
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Filter to only H-bonds
        hbond_result = result.filter_by_type([InteractionType.HBOND])
        
        for interaction in hbond_result.interactions:
            assert interaction.interaction_type == InteractionType.HBOND
        
        assert hbond_result.n_interactions <= result.n_interactions

    def test_duplicate_resids_get_unique_chains_and_contacts(self, tmp_path):
        """Two copies of residues 1–5 without chainIDs become chains A and B."""
        from MDAnalysis import Universe

        pdb_path = tmp_path / "homodimer.pdb"
        pdb_path.write_text(_homodimer_pdb_duplicate_resids())

        analyzer = ContactAnalyzer(scoring="binary")
        result = analyzer.analyze(str(pdb_path))

        prepped = Path(result.metadata["prepped_pdb"])
        assert prepped.exists()
        assert prepped.name == "homodimer_prepped.pdb"

        prepped_universe = Universe(str(prepped))
        assert set(prepped_universe.atoms.chainIDs) == {"A", "B"}
        for resid in range(1, 6):
            chains = {
                str(atom.chainID)
                for atom in prepped_universe.select_atoms(f"resid {resid}")
            }
            assert chains == {"A", "B"}

        assert result.n_interactions > 0
        endpoint_chains = {
            interaction.endpoint1.chain for interaction in result.interactions
        } | {
            interaction.endpoint2.chain for interaction in result.interactions
        }
        assert endpoint_chains == {"A", "B"}
        assert any(
            {interaction.endpoint1.chain, interaction.endpoint2.chain} == {"A", "B"}
            for interaction in result.interactions
        )


def _pdb_chain_column(path: Path) -> list[str]:
    chains = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            chains.append(line[21].strip())
    return chains


def _pqr_chain_column(path: Path) -> list[str]:
    chains = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        fields = line.split()
        assert len(fields) == 11, line
        chains.append(fields[4])
    return chains


def test_prepped_pqr_chain_ids_match_pdb(tmp_path):
    """Chain letters in a prepped PQR must match the prepped PDB atom for atom."""
    from MDAnalysis import Universe

    from kinship.preparation.prep_topology import (
        assign_chain_ids,
        load_prepped_universe,
        write_prepped_pdb,
        write_prepped_pqr,
    )

    src = tmp_path / "homodimer.pdb"
    src.write_text(_homodimer_pdb_duplicate_resids())
    universe = Universe(str(src))
    universe.add_TopologyAttr(
        "charges", np.linspace(-0.5, 0.5, universe.atoms.n_atoms)
    )
    assign_chain_ids(universe)

    pdb_path = tmp_path / "homodimer_prepped.pdb"
    pqr_path = tmp_path / "homodimer_prepped.pqr"
    write_prepped_pdb(universe, pdb_path)
    write_prepped_pqr(universe, pqr_path)

    pdb_chains = _pdb_chain_column(pdb_path)
    pqr_chains = _pqr_chain_column(pqr_path)
    assert pdb_chains == pqr_chains
    assert set(pqr_chains) == {"A", "B"}

    reloaded_pdb = Universe(str(pdb_path))
    reloaded_pqr = load_prepped_universe(pqr_path)
    assert list(reloaded_pqr.atoms.chainIDs) == list(reloaded_pdb.atoms.chainIDs)


def test_prepped_pqr_resid_over_999_reloads(tmp_path):
    """Residue numbers >= 1000 must stay a separate PQR field from the chain."""
    from MDAnalysis import Universe

    from kinship.preparation.prep_topology import write_prepped_pqr

    pdb = tmp_path / "high_resid.pdb"
    pdb.write_text(
        "ATOM      1  O   WAT A   1      44.019  28.634  -6.868  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    universe.residues[0].resid = 1000
    universe.add_TopologyAttr("charges", [-0.834])
    pqr = tmp_path / "high_resid.pqr"
    write_prepped_pqr(universe, pqr)
    fields = [
        line.split()
        for line in pqr.read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    assert all(len(row) == 11 for row in fields)
    assert fields[0][4] == "A"
    assert fields[0][5] == "1000"
    reloaded = Universe(str(pqr))
    assert int(reloaded.atoms[0].resid) == 1000


def _homodimer_pdb_duplicate_resids() -> str:
    """Two ALA 1–5 copies, blank chainIDs, close enough for inter-copy contacts."""
    atom_offsets = (
        ("N", 0.000, 0.000, 0.000, "N"),
        ("CA", 1.500, 0.000, 0.000, "C"),
        ("C", 2.000, 1.400, 0.000, "C"),
        ("O", 1.500, 2.400, 0.000, "O"),
        ("CB", 2.000, -0.800, 1.200, "C"),
        ("H", 0.000, 0.000, 20.000, "H"),
    )
    lines = []
    serial = 1
    for copy_y in (0.0, 3.5):
        for resid in range(1, 6):
            origin_x = (resid - 1) * 3.8
            for name, dx, dy, dz, element in atom_offsets:
                lines.append(
                    f"ATOM  {serial:5d} {name:^4s} ALA  {resid:4d}    "
                    f"{origin_x + dx:8.3f}{copy_y + dy:8.3f}{dz:8.3f}"
                    f"  1.00  0.00          {element:>2s}"
                )
                serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def _dna_universe():
    """Minimal DG/DA/DC system with overlapping residue numbers on two chains."""
    from MDAnalysis import Universe

    names = [
        "P", "C4'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4",
        "P", "C4'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4",
        "P", "C4'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6",
    ]
    coords = np.array(
        [
            (-2.5, 1.5, 2.0), (-1.5, 0.5, 1.0), (0.0, 0.0, 0.0), (1.2, 0.7, 0.0),
            (2.3, 0.0, 0.0), (2.0, -1.3, 0.0), (2.8, -2.5, 0.0), (4.0, -2.5, 0.0),
            (2.0, -3.6, 0.0), (0.7, -3.6, 0.0), (0.0, -4.8, 0.0), (0.0, -2.4, 0.0),
            (0.5, -1.2, 0.0),
            (-2.5, 1.5, 5.4), (-1.5, 0.5, 4.4), (0.0, 0.0, 3.4), (1.2, 0.7, 3.4),
            (2.3, 0.0, 3.4), (2.0, -1.3, 3.4), (2.8, -2.5, 3.4), (4.0, -2.5, 3.4),
            (2.0, -3.6, 3.4), (0.7, -3.6, 3.4), (0.0, -2.4, 3.4), (0.5, -1.2, 3.4),
            (5.5, -3.5, 2.0), (5.0, -3.0, 1.0), (3.2, -3.8, 0.0), (2.0, -4.8, 0.0),
            (1.2, -5.6, 0.0), (1.8, -2.4, 0.0), (2.8, -1.3, 0.0), (2.6, 0.0, 0.0),
            (4.1, -1.6, 0.0), (4.3, -3.0, 0.0),
        ],
        dtype=float,
    )
    universe = Universe.empty(
        len(names),
        n_residues=3,
        n_segments=2,
        atom_resindex=[0] * 13 + [1] * 12 + [2] * 10,
        residue_segindex=[0, 0, 1],
        trajectory=True,
    )
    universe.add_TopologyAttr("names", names)
    universe.add_TopologyAttr("resnames", ["DG", "DA", "DC"])
    universe.add_TopologyAttr("resids", [1, 2, 1])
    universe.add_TopologyAttr("chainIDs", ["A"] * 25 + ["B"] * 10)
    universe.add_TopologyAttr("segids", ["A", "B"])
    universe.atoms.positions = coords
    return universe


class TestAnalyzeKeywords:
    """Breaking keyword names, validation, unused-option warnings, kwargs merge."""

    def _tiny_pdb(self, tmp_path):
        pdb = tmp_path / "one.pdb"
        pdb.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      2  H   ALA A   1       0.000   0.000  20.000  1.00  0.00           H\n"
            "END\n"
        )
        return pdb

    def test_stride_must_be_at_least_one(self, tmp_path):
        analyzer = ContactAnalyzer()
        with pytest.raises(ValueError, match="stride"):
            analyzer.analyze(str(self._tiny_pdb(tmp_path)), stride=0)

    def test_n_jobs_cannot_be_zero(self, tmp_path):
        analyzer = ContactAnalyzer()
        with pytest.raises(ValueError, match="n_jobs"):
            analyzer.analyze(str(self._tiny_pdb(tmp_path)), n_jobs=0)

    def test_unused_n_jobs_warns_on_single_frame(self, tmp_path):
        analyzer = ContactAnalyzer()
        with pytest.warns(UserWarning, match="n_jobs has no effect"):
            analyzer.analyze(str(self._tiny_pdb(tmp_path)), n_jobs=2)

    def test_kin_add_structure_merges_include_waters(self, tmp_path):
        from kinship.kin.kin_network import KINNetwork

        network = KINNetwork()
        network.add_structure("s", topology=str(self._tiny_pdb(tmp_path)), include_waters=False)


class TestNucleicAcidChainAwarePairs:
    """Opposite-strand bases that share a residue number must remain distinct."""

    def test_candidate_pairs_include_opposite_strand_same_resid(self):
        analyzer = ContactAnalyzer()
        universe = _dna_universe()
        pairs = analyzer._get_candidate_pairs(
            universe,
            analyzer._candidate_atoms(universe, 1, 2),
            water_names=DEFAULT_WATER_NAMES,
            include_waters=False,
        )
        assert (1, "A", 1, "B", "PROT") in pairs
        assert any(
            {res1, res2} == {1, 2} and chain1 == "A" and chain2 == "A"
            for res1, chain1, res2, chain2, _label in pairs
        )

    def test_base_pair_detector_does_not_mix_chains(self):
        from MDAnalysis import Universe
        from kinship.contacts.detectors.base_pair import BasePairDetector

        # An A·T pair on opposite strands, both numbered 1.
        names = ["N6", "H61", "N1", "O4", "N3", "H3"]
        universe = Universe.empty(
            6, n_residues=2, n_segments=2, atom_resindex=[0, 0, 0, 1, 1, 1],
            residue_segindex=[0, 1], trajectory=True,
        )
        universe.add_TopologyAttr("names", names)
        universe.add_TopologyAttr("resnames", ["DA", "DT"])
        universe.add_TopologyAttr("resids", [1, 1])
        universe.add_TopologyAttr("chainIDs", ["A"] * 3 + ["B"] * 3)
        universe.add_TopologyAttr("segids", ["A", "B"])
        universe.atoms.positions = np.array(
            [(0, 0, 0), (0, 0, 1.01), (0, 1, 0), (0, 0, 3), (0, 1, 3), (0, 1, 1.99)], dtype=float
        )
        mixed = BasePairDetector().detect(1, 1, universe)
        split = BasePairDetector().detect(1, 1, universe, chain1="A", chain2="B")
        assert split is not None
        assert split[0].endpoint1.chain == "A"
        assert split[0].endpoint2.chain == "B"
        assert split[0].endpoint1.name == "DA"
        assert split[0].endpoint2.name == "DT"
        if mixed is not None:
            assert mixed[0].endpoint1.name == mixed[0].endpoint2.name

    def test_residue_selection_skips_missing_chainids(self):
        from MDAnalysis import Universe
        from kinship.contacts.detectors.base import residue_atom_selection

        universe = Universe.empty(
            2,
            n_residues=2,
            n_segments=2,
            atom_resindex=[0, 1],
            residue_segindex=[0, 1],
            trajectory=True,
        )
        universe.add_TopologyAttr("names", ["P", "P"])
        universe.add_TopologyAttr("resnames", ["DG", "DC"])
        universe.add_TopologyAttr("resids", [1, 1])
        universe.add_TopologyAttr("segids", ["A", "B"])
        selection = residue_atom_selection(1, "A", universe)
        assert "chainID" not in selection
        assert "segid A" in selection
        atoms = universe.select_atoms(selection)
        assert len(atoms) == 1
        assert atoms[0].segid == "A"


# ============================================================================
# Pi-Pi and Cation-Pi Specific Tests
# ============================================================================

class TestPiPiAndCationPi:
    """
    Specific tests for pi-pi and cation-pi interactions.
    
    These tests verify that KINSHIP correctly implements these interaction
    types that were previously only in KIN (not in KIF).
    """
    
    def test_pipi_geometric_criteria(self, universe):
        """Test that pi-pi detection uses correct geometric criteria."""
        detector = PiPiDetector(cutoff=7.2, detailed_classification=True)
        
        # Find all aromatic residues
        aromatic = universe.select_atoms("resname TYR PHE TRP").residues
        
        all_pipi = []
        for i in range(len(aromatic)):
            for j in range(i + 1, len(aromatic)):
                res1 = int(aromatic[i].resid)
                res2 = int(aromatic[j].resid)
                result = detector.detect(res1, res2, universe)
                if result:
                    all_pipi.extend(result)
        
        print(f"Found {len(all_pipi)} pi-pi interactions")
        for pp in all_pipi:
            print(f"  {pp.to_string()}, distance={pp.distance:.2f}Å, "
                  f"subtype={pp.metadata.get('subtype', 'N/A')}")
    
    def test_cationpi_geometric_criteria(self, universe):
        """Test that cation-pi detection uses correct geometric criteria."""
        detector = CationPiDetector(cutoff=6.0, angle_tolerance=30.0)
        
        # Find all cationic and aromatic residues
        cationic = universe.select_atoms("resname LYS ARG").residues
        aromatic = universe.select_atoms("resname TYR PHE TRP").residues
        
        all_catpi = []
        for cat in cationic:
            for arom in aromatic:
                res1 = int(cat.resid)
                res2 = int(arom.resid)
                if abs(res2 - res1) < 3:
                    continue
                result = detector.detect(res1, res2, universe)
                if result:
                    all_catpi.extend(result)
        
        print(f"Found {len(all_catpi)} cation-pi interactions")
        for cp in all_catpi:
            print(f"  {cp.to_string()}, distance={cp.distance:.2f}Å")
    
    def test_all_six_types_detected(self, universe):
        """Verify all 6 interaction types can be detected in a protein."""
        analyzer = ContactAnalyzer()
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        types_found = {i.interaction_type for i in result.interactions}
        
        print(f"Interaction types detected: {[t.to_string() for t in types_found]}")
        
        # We expect at least hbond and vdw in any protein
        assert InteractionType.HBOND in types_found or InteractionType.VDW in types_found
        
        # Check counts
        type_counts = {}
        for interaction in result.interactions:
            t = interaction.interaction_type.to_string()
            type_counts[t] = type_counts.get(t, 0) + 1
        
        print("Interaction counts by type:")
        for t, count in sorted(type_counts.items()):
            print(f"  {t}: {count}")


# ============================================================================
# Binary vs Sigmoid Comparison Tests
# ============================================================================

class TestBinaryVsSigmoid:
    """Compare binary and sigmoid scoring approaches."""
    
    def test_same_interactions_detected(self, universe):
        """Both scorers should detect the same interactions in single frame."""
        binary_analyzer = ContactAnalyzer(scoring="binary")
        sigmoid_analyzer = ContactAnalyzer(scoring="sigmoid")
        
        binary_result = binary_analyzer.analyze(str(TEST_PDB_WITH_H))
        sigmoid_result = sigmoid_analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Both should find the same interactions
        binary_pairs = {(i.endpoint1.number, i.endpoint2.number, i.interaction_type) 
                       for i in binary_result.interactions}
        sigmoid_pairs = {(i.endpoint1.number, i.endpoint2.number, i.interaction_type)
                        for i in sigmoid_result.interactions}
        
        # Should be mostly the same
        overlap = binary_pairs & sigmoid_pairs
        print(f"Binary: {len(binary_pairs)} interactions")
        print(f"Sigmoid: {len(sigmoid_pairs)} interactions")
        print(f"Overlap: {len(overlap)} interactions")
        
        # At least 80% overlap expected
        assert len(overlap) >= 0.8 * min(len(binary_pairs), len(sigmoid_pairs))


def test_merge_pads_contacts_that_have_no_trajectory_scores():
    import pandas as pd

    trajectory = ContactResult(
        interactions=[
            Interaction(
                Endpoint.from_residue("ALA", 1),
                Endpoint.from_residue("GLY", 2),
                InteractionType.VDW,
            )
        ],
        scores=pd.DataFrame({"ALA1 GLY2 vdw sc-sc": [0.2, 0.0, 0.8]}),
        scoring_type="sigmoid",
    )
    ligand = ContactResult(
        interactions=[
            Interaction(
                Endpoint.from_residue("ATP", 59, chain="A"),
                Endpoint.from_residue("LYS", 10, chain="A"),
                InteractionType.HBOND,
            )
        ],
        scores=None,
    )
    merged = trajectory.merge(ligand, name="trajectory_with_ligand")
    assert len(merged.interactions) == 2
    assert merged.scores.shape == (3, 2)
    assert merged.scores.iloc[:, 1].tolist() == [1.0, 1.0, 1.0]


def test_merge_attaches_water_sites_to_the_ligand_node():
    from kinship.core.interaction_types import InteractionType
    from kinship.core.endpoints import Endpoint, MoleculeKind

    sites = ContactResult(
        interactions=[
            Interaction(
                Endpoint.from_residue("atp", 59, chain="X"),
                Endpoint(
                    MoleculeKind.WATER_SITE,
                    "WCL",
                    1001,
                    coordinate=(1.0, 2.0, 3.0),
                    attributes={"site_id": 1001},
                ),
                InteractionType.VDW,
            )
        ]
    )
    ligand = ContactResult(
        interactions=[
            Interaction(
                Endpoint.from_residue("atp", 59, chain="A"),
                Endpoint.from_residue("THR", 37, chain="X"),
                InteractionType.HBOND,
            )
        ],
        metadata={"source": "ligand_analysis", "ligand_name": "atp"},
    )
    merged = sites.merge(ligand, name="trajectory_with_ligand")
    ligand_edges = [
        interaction
        for interaction in merged.interactions
        if any(endpoint.name == "atp" and endpoint.chain == "A" for endpoint in (
            interaction.endpoint1, interaction.endpoint2
        ))
    ]
    assert len(ligand_edges) == 2
    assert any(
        endpoint.name == "WCL"
        for interaction in ligand_edges
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
    )


def _two_run_water_system(tmp_path):
    """MINI_PDB_WITH_WATER plus a water by ALA 5, outside 8 Å of ALA 1; two 3-frame runs.

    HOH 10 sits 3.1 Å from ALA 1 O on every frame. HOH 12 sits 2.6 Å from
    ALA 5 O and 8.3 Å from ALA 1.
    """
    from MDAnalysis import Universe, Writer

    extra = "HETATM   13  O   HOH A  12       9.500   5.000   0.000  1.00  0.00           O\n"
    pdb_path = tmp_path / "two_runs.pdb"
    pdb_path.write_text(MINI_PDB_WITH_WATER.replace("END\n", extra + "END\n"))
    universe = Universe(str(pdb_path))
    runs = []
    for run in range(2):
        dcd_path = tmp_path / f"run_{run}.dcd"
        with Writer(str(dcd_path), n_atoms=universe.atoms.n_atoms) as writer:
            for _ in range(3):
                writer.write(universe.atoms)
        runs.append(str(dcd_path))
    return str(pdb_path), runs


def _endpoint_names(result):
    return {
        endpoint.name
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
    }


def test_detailed_active_region_limits_waters(tmp_path):
    """Detailed analysis honors active_region and reads every run with n_jobs>1."""
    pdb_path, runs = _two_run_water_system(tmp_path)
    analyzer = ContactAnalyzer(scoring="binary")
    kwargs = dict(fast=False, n_jobs=2, include_waters=True, water_contacts_only=True)

    everywhere = analyzer.analyze(pdb_path, runs, **kwargs)
    region = analyzer.analyze(pdb_path, runs, active_region="resid 1", **kwargs)

    def water_partners(result):
        return {
            (interaction.endpoint1.number, interaction.endpoint2.number)
            for interaction in result.interactions
        }

    assert {(1, 10), (5, 12)} <= {tuple(sorted(pair)) for pair in water_partners(everywhere)}
    assert {tuple(sorted(pair)) for pair in water_partners(region)} == {(1, 10)}
    assert region.metadata["frames_analyzed"] == 6
    assert len(region.scores) == 6


def test_detailed_clustered_waters_become_density_sites(tmp_path):
    """Detailed clustered mode maps waters onto density sites, as fast mode does."""
    pdb_path, runs = _two_run_water_system(tmp_path)
    result = ContactAnalyzer(scoring="binary").analyze(
        pdb_path,
        runs,
        fast=False,
        n_jobs=2,
        include_waters=True,
        water_contacts_only=True,
        water_mode="clustered",
        active_region="resid 1",
        site_output=None,
        scratch_dir=str(tmp_path),
    )

    assert _endpoint_names(result) == {"ALA", "WCL"}
    (contact,) = result.interactions
    site = contact.endpoint1 if contact.endpoint1.name == "WCL" else contact.endpoint2
    assert site.kind == MoleculeKind.WATER_SITE
    assert np.allclose(site.coordinate, (4.0, 0.5, 0.0), atol=0.5)
    assert result.metadata["water_mode"] == "clustered"
    assert list(result.metadata["water_sites"]) == [str(site.number)]
    assert result.scores.to_numpy().tolist() == [[1.0]] * 6
    # The aligned trajectory lived in a scratch folder that is removed afterwards.
    assert not list(tmp_path.glob("kinship-*"))


def test_waters_sharing_a_number_map_to_their_own_sites(tmp_path):
    """Two waters numbered 10 (chains A and B, as after a .gro wraps) go to their own sites."""
    from MDAnalysis import Universe

    from kinship.contacts.contact_analyzer import _waters_to_sites

    pdb_path = tmp_path / "wrapped.pdb"
    pdb_path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   5      20.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  O   HOH A  10       3.000   0.000   0.000  1.00  0.00           O\n"
        "HETATM    4  O   HOH B  10      23.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb_path))

    def contact(resid, water_chain):
        return Interaction(
            Endpoint.from_residue("ALA", resid, chain="A"),
            Endpoint.from_residue("HOH", 10, chain=water_chain),
            InteractionType.HBOND,
        )

    sites = {1001: np.array([3.0, 0.0, 0.0]), 1002: np.array([23.0, 0.0, 0.0])}
    mapped = _waters_to_sites([contact(1, "A"), contact(5, "B")], universe, None, sites, 1.5)

    site_by_residue = {
        interaction.endpoint1.number if interaction.endpoint1.name == "ALA" else interaction.endpoint2.number:
        interaction.endpoint2.number if interaction.endpoint2.name == "WCL" else interaction.endpoint1.number
        for interaction in mapped
    }
    assert site_by_residue == {1: 1001, 5: 1002}


def test_multi_file_universe_reports_every_file(tmp_path):
    """Parallel workers reopen every run, not just the first, when given only the Universe."""
    from MDAnalysis import Universe

    from kinship.contacts.fast.trajectory import _trajectory_filename

    pdb_path, runs = _two_run_water_system(tmp_path)
    universe = Universe(pdb_path, runs)
    assert _trajectory_filename(universe, None) == tuple(runs)
    assert _trajectory_filename(universe, runs) == tuple(runs)


def test_detailed_scores_are_labeled_binary(tmp_path):
    """Detailed analysis records presence, so a sigmoid scorer still gives binary scores."""
    pdb_path, runs = _two_run_water_system(tmp_path)
    with pytest.warns(UserWarning, match="sigmoid scoring needs fast=True"):
        result = ContactAnalyzer(scoring="sigmoid").analyze(
            pdb_path, runs, fast=False, include_waters=True, water_contacts_only=True
        )
    assert result.scoring_type == "binary"
    assert set(np.unique(result.scores.to_numpy())) <= {0.0, 1.0}


def _parts_by_pair_and_type(result):
    """(residue pair, type) -> (parts of the first residue, parts of the second), pair in number order."""
    found = {}
    for interaction in result.interactions:
        first, second = interaction.endpoint1, interaction.endpoint2
        if first.number > second.number:
            first, second = second, first
        key = (first.number, second.number, interaction.interaction_type)
        parts = found.setdefault(key, (set(), set()))
        parts[0].add(first.part)
        parts[1].add(second.part)
    return found


def _residue_parts(labels):
    """Parts a set of labels covers; ``wc`` is main chain and side chain."""
    return set().union(*({"mc", "sc"} if label == "wc" else {label} for label in labels))


def test_fast_and_detailed_paths_agree_on_parts(tmp_path):
    """Where both paths give a residue pair one type, they give it the same parts.

    The detailed path keeps one contact per part pair; the fast path keeps one
    per residue pair, its parts combined over the frames. Fast hydrogen bonds
    use stricter criteria, so they may cover fewer parts than detailed ones.
    Protein–protein and protein–GTP contacts of 1XTS are compared.
    """
    from MDAnalysis import Universe, Writer

    pdb = str(TEST_PDB_WITH_H)
    dcd = str(tmp_path / "frames.dcd")
    universe = Universe(pdb)
    with Writer(dcd, n_atoms=universe.atoms.n_atoms) as writer:
        for _ in range(2):
            writer.write(universe.atoms)

    def run(fast):
        loaded = Universe(pdb, dcd)
        loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return ContactAnalyzer()._analyze_universe(
                loaded, pdb, trajectory=dcd, fast=fast, ligands=["GTP"]
            )

    fast = _parts_by_pair_and_type(run(True))
    detailed = _parts_by_pair_and_type(run(False))
    shared = sorted(fast.keys() & detailed.keys(), key=str)
    assert len(shared) > 300
    assert {key[2] for key in shared} >= {
        InteractionType.VDW,
        InteractionType.HBOND,
        InteractionType.HYDROPHOBIC,
        InteractionType.SALT_BRIDGE,
    }
    assert any(179 in key[:2] for key in shared)

    for key in shared:
        for side in (0, 1):
            fast_parts = fast[key][side]
            assert len(fast_parts) == 1, (key, fast_parts)
            fast_covers = _residue_parts(fast_parts)
            detailed_covers = _residue_parts(detailed[key][side])
            if key[2] == InteractionType.HBOND:
                assert fast_covers <= detailed_covers, (key, side, fast[key], detailed[key])
            else:
                assert fast_covers == detailed_covers, (key, side, fast[key], detailed[key])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


WATER_GEOMETRY_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.500   2.400   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       2.000  -0.800   1.200  1.00  0.00           C
ATOM      6  H   ALA A   1       0.000   0.000  20.000  1.00  0.00           H
HETATM    7  O   HOH A  10       1.500   5.300   0.000  1.00  0.00           O
HETATM    8  H1  HOH A  10       1.500   4.350   0.000  1.00  0.00           H
HETATM    9  H2  HOH A  10       2.400   5.600   0.000  1.00  0.00           H
HETATM   10  O   HOH A  11       4.400   2.400   0.000  1.00  0.00           O
HETATM   11  H1  HOH A  11       5.350   2.400   0.000  1.00  0.00           H
HETATM   12  H2  HOH A  11       4.700   3.300   0.000  1.00  0.00           H
END
"""


def test_water_contacts_only_does_not_change_water_contacts(tmp_path):
    """HOH 10 donates an H-bond to ALA O; HOH 11 is 2.9 Å away with its hydrogens pointing off."""
    pdb = tmp_path / "waters.pdb"
    pdb.write_text(WATER_GEOMETRY_PDB)
    analyzer = ContactAnalyzer(scoring="binary")

    def water_contacts(**kwargs):
        result = analyzer.analyze(str(pdb), include_waters=True, fast=False, **kwargs)
        return sorted(i.to_string() for i in result.interactions if i.endpoint1.is_water or i.endpoint2.is_water)

    assert water_contacts() == water_contacts(water_contacts_only=True) == ["ALA1 HOH10 hbond mc-mc"]


def _mini_charged_trajectory(directory):
    """``mini_fast.pqr`` and a two-frame ``mini_fast.dcd`` in ``directory``.

    Workers reopen the topology, so its charges must be in the file: a PQR.
    """
    from MDAnalysis import Universe, Writer

    pdb_path = directory / "mini_fast.pdb"
    dcd_path = directory / "mini_fast.dcd"
    pqr_path = directory / "mini_fast.pqr"
    pdb_path.write_text(MINI_PDB_WITH_WATER)
    universe = Universe(str(pdb_path))
    with Writer(str(dcd_path), n_atoms=universe.atoms.n_atoms) as writer:
        writer.write(universe.atoms)
        universe.atoms.positions = universe.atoms.positions + 0.05
        writer.write(universe.atoms)
    universe.add_TopologyAttr("charges", np.zeros(universe.atoms.n_atoms))
    universe.add_TopologyAttr("radii", np.ones(universe.atoms.n_atoms))
    universe.atoms.write(str(pqr_path))
    return pqr_path, dcd_path
