"""
Tests for legacy KIN and KIF format loaders.
"""

import pytest
import tempfile
from pathlib import Path

from kinship.contacts import load_kin_pdb, load_kin_md, load_kif, load_legacy
from kinship.core import InteractionType


class TestKinPdbLoader:
    """Tests for KIN PDB format loading."""
    
    def test_load_basic_contacts(self, tmp_path):
        """Test loading basic KIN PDB format."""
        content = """Res1 Res2 Interaction_Type Residue_Parts 
SER1 ARG5 hbond mc-mc
ASP2 ARG6 hbond mc-mc
GLU4 LYS10 saltbridge sc-sc
LEU7 VAL20 hydrophobic sc-sc
ARG17 PHE39 cationpi sc-sc
ALA3 VAL31 vdw sc-sc
"""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_kin_pdb(filepath)
        
        assert len(result.interactions) == 6
        assert result.scores.shape == (1, 6)
        assert all(result.scores.iloc[0] == 1.0)
        assert result.metadata['source_format'] == 'kin_pdb'
        assert result.metadata['scoring_type'] == 'binary'
    
    def test_parse_residue_names_and_numbers(self, tmp_path):
        """Test correct parsing of residue info."""
        content = """SER1 ARG261 hbond mc-sc
GLY100 PHE200 hydrophobic sc-sc
"""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_kin_pdb(filepath)
        
        assert result.interactions[0].endpoint1.name == "SER"
        assert result.interactions[0].endpoint1.number == 1
        assert result.interactions[0].endpoint2.name == "ARG"
        assert result.interactions[0].endpoint2.number == 261
        
        assert result.interactions[1].endpoint1.name == "GLY"
        assert result.interactions[1].endpoint1.number == 100
        assert result.interactions[1].endpoint2.name == "PHE"
        assert result.interactions[1].endpoint2.number == 200
    
    def test_interaction_type_mapping(self, tmp_path):
        """Test all interaction types are correctly mapped."""
        content = """ALA1 ALA2 hbond sc-sc
ALA1 ALA3 saltbridge sc-sc
ALA1 ALA4 hydrophobic sc-sc
ALA1 ALA5 pipi sc-sc
ALA1 ALA6 cationpi sc-sc
ALA1 ALA7 vdw sc-sc
"""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_kin_pdb(filepath)
        
        assert result.interactions[0].interaction_type == InteractionType.HBOND
        assert result.interactions[1].interaction_type == InteractionType.SALT_BRIDGE
        assert result.interactions[2].interaction_type == InteractionType.HYDROPHOBIC
        assert result.interactions[3].interaction_type == InteractionType.PI_PI
        assert result.interactions[4].interaction_type == InteractionType.CATION_PI
        assert result.interactions[5].interaction_type == InteractionType.VDW
    
    def test_residue_parts_parsing(self, tmp_path):
        """Test residue parts are correctly parsed."""
        content = """SER1 ARG5 hbond mc-mc
ASP2 LYS10 hbond sc-mc
LEU7 VAL20 hydrophobic sc-sc
"""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_kin_pdb(filepath)
        
        assert result.interactions[0].endpoint1.part == "mc"
        assert result.interactions[0].endpoint2.part == "mc"
        assert result.interactions[1].endpoint1.part == "sc"
        assert result.interactions[1].endpoint2.part == "mc"
    
    def test_empty_file(self, tmp_path):
        """Test handling of empty file."""
        filepath = tmp_path / "empty.txt"
        filepath.write_text("")
        
        result = load_kin_pdb(filepath)
        
        assert len(result.interactions) == 0
        assert result.scores.empty
    
    def test_skip_header_line(self, tmp_path):
        """Test that header line is properly skipped."""
        content = """Res1 Res2 Interaction_Type Residue_Parts
SER1 ARG5 hbond mc-mc
"""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_kin_pdb(filepath)
        
        assert len(result.interactions) == 1
        assert result.interactions[0].endpoint1.name == "SER"


class TestKinMdLoader:
    """Tests for KIN MD format loading."""
    
    def test_load_comma_separated(self, tmp_path):
        """Test loading comma-separated MD format."""
        content = "SER1 ARG5 hbond mc-mc,ASP2 ARG6 hbond mc-mc,GLU4 LYS10 saltbridge sc-sc"
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kin_md(filepath)
        
        assert len(result.interactions) == 3
        assert result.scores.shape == (1, 3)
        assert result.metadata['source_format'] == 'kin_md'
    
    def test_parse_all_interaction_types(self, tmp_path):
        """Test all interaction types in MD format."""
        content = "ALA1 ALA2 hbond sc-sc,ALA1 ALA3 saltbridge sc-sc,ALA1 ALA4 hydrophobic sc-sc"
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kin_md(filepath)
        
        assert result.interactions[0].interaction_type == InteractionType.HBOND
        assert result.interactions[1].interaction_type == InteractionType.SALT_BRIDGE
        assert result.interactions[2].interaction_type == InteractionType.HYDROPHOBIC


class TestKifLoader:
    """Tests for KIF format loading."""
    
    def test_load_basic_kif_format(self, tmp_path):
        """Test loading basic KIF format with scores."""
        content = """3Trp 6Arg Hbond,5Arg 8Thr Hbond,9Ile 85Leu Hydrophobic
5.4286,4.9262,0.536
1.2235,4.9259,0.9616
2.4609,3.6023,2.0134
"""
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kif(filepath)
        
        assert len(result.interactions) == 3
        assert result.scores.shape == (3, 3)  # 3 frames, 3 contacts
        assert result.metadata['source_format'] == 'kif'
        assert result.metadata['scoring_type'] == 'continuous'
        assert result.metadata['n_frames'] == 3
    
    def test_kif_residue_parsing(self, tmp_path):
        """Test KIF residue format (number before name)."""
        content = """3Trp 6Arg Hbond,100Gly 200Phe Hydrophobic
1.0,2.0
"""
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kif(filepath)
        
        # First contact: 3Trp - 6Arg
        assert result.interactions[0].endpoint1.name == "TRP"
        assert result.interactions[0].endpoint1.number == 3
        assert result.interactions[0].endpoint2.name == "ARG"
        assert result.interactions[0].endpoint2.number == 6
        
        # Second contact: 100Gly - 200Phe
        assert result.interactions[1].endpoint1.name == "GLY"
        assert result.interactions[1].endpoint1.number == 100
        assert result.interactions[1].endpoint2.name == "PHE"
        assert result.interactions[1].endpoint2.number == 200
    
    def test_kif_interaction_type_mapping(self, tmp_path):
        """Test KIF interaction type mapping including 'Other' -> VDW."""
        content = """1Ala 2Ala Hbond,1Ala 3Ala Saltbr,1Ala 4Ala Hydrophobic,1Ala 5Ala Other
1.0,2.0,3.0,4.0
"""
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kif(filepath)
        
        assert result.interactions[0].interaction_type == InteractionType.HBOND
        assert result.interactions[1].interaction_type == InteractionType.SALT_BRIDGE
        assert result.interactions[2].interaction_type == InteractionType.HYDROPHOBIC
        assert result.interactions[3].interaction_type == InteractionType.VDW  # Other -> VDW
    
    def test_kif_occupancy_calculation(self, tmp_path):
        """Test that occupancy is calculated from mean scores."""
        content = """1Ala 2Ala Hbond
10.0
10.0
10.0
"""
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kif(filepath)
        
        # Continuous KIF scores: occupancy is the mean score, everywhere it is reported.
        assert result.interactions[0].occupancy == pytest.approx(10.0)
        assert list(result.get_occupancies().values()) == [pytest.approx(10.0)]
        assert result.to_dataframe()["occupancy"].tolist() == [pytest.approx(10.0)]
    
    def test_kif_continuous_scores(self, tmp_path):
        """Test that continuous scores are preserved in DataFrame."""
        content = """1Ala 2Ala Hbond,3Ala 4Ala Hydrophobic
1.5,2.5
3.0,4.0
"""
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_kif(filepath)
        
        assert result.scores.iloc[0, 0] == pytest.approx(1.5)
        assert result.scores.iloc[0, 1] == pytest.approx(2.5)
        assert result.scores.iloc[1, 0] == pytest.approx(3.0)
        assert result.scores.iloc[1, 1] == pytest.approx(4.0)
    
    def test_empty_kif_file(self, tmp_path):
        """Test handling of empty KIF file."""
        filepath = tmp_path / "empty.csv"
        filepath.write_text("")
        
        result = load_kif(filepath)
        
        assert len(result.interactions) == 0
        assert result.scores.empty


class TestLoadLegacy:
    """Tests for auto-detecting legacy format loader."""
    
    def test_auto_detect_kin_pdb(self, tmp_path):
        """Test auto-detection of KIN PDB format."""
        content = """Res1 Res2 Interaction_Type Residue_Parts 
SER1 ARG5 hbond mc-mc
"""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_legacy(filepath)
        
        assert result.metadata['source_format'] == 'kin_pdb'
    
    def test_auto_detect_kin_md(self, tmp_path):
        """Test auto-detection of KIN MD format."""
        content = "SER1 ARG5 hbond mc-mc,ASP2 ARG6 hbond mc-mc"
        filepath = tmp_path / "KIN_MD_contacts.csv"
        filepath.write_text(content)
        
        result = load_legacy(filepath)
        
        assert result.metadata['source_format'] == 'kin_md'
    
    def test_auto_detect_kif(self, tmp_path):
        """Test auto-detection of KIF format."""
        content = """3Trp 6Arg Hbond,5Arg 8Thr Hbond
5.4286,4.9262
"""
        filepath = tmp_path / "kif_contacts.csv"
        filepath.write_text(content)
        
        result = load_legacy(filepath)
        
        assert result.metadata['source_format'] == 'kif'
    
    def test_explicit_format_kin_pdb(self, tmp_path):
        """Test explicit format specification."""
        content = "SER1 ARG5 hbond mc-mc"
        filepath = tmp_path / "contacts.txt"
        filepath.write_text(content)
        
        result = load_legacy(filepath, format='kin_pdb')
        
        assert result.metadata['source_format'] == 'kin_pdb'
    
    def test_explicit_format_kif(self, tmp_path):
        """Test explicit KIF format specification."""
        content = """3Trp 6Arg Hbond
5.4286
"""
        filepath = tmp_path / "contacts.csv"
        filepath.write_text(content)
        
        result = load_legacy(filepath, format='kif')
        
        assert result.metadata['source_format'] == 'kif'
    
    def test_invalid_format_raises(self, tmp_path):
        """Test that invalid format raises ValueError."""
        filepath = tmp_path / "contacts.txt"
        filepath.write_text("test")
        
        with pytest.raises(ValueError, match="Unknown format"):
            load_legacy(filepath, format='invalid')


class TestRealFiles:
    """Tests using the actual example files."""
    
    @pytest.fixture
    def example_dir(self):
        """Return path to example files directory."""
        return Path(__file__).resolve().parents[1] / "kin_kif_examples"
    
    def test_load_real_kin_pdb(self, example_dir):
        """Test loading real KIN PDB contacts file."""
        filepath = example_dir / "KIN_PDB_contacts.txt"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kin_pdb(filepath)
        
        assert len(result.interactions) > 0
        assert result.metadata['source_format'] == 'kin_pdb'
        
        # Check some expected interaction types are present
        types = {i.interaction_type for i in result.interactions}
        assert InteractionType.HBOND in types
    
    def test_load_real_kin_md(self, example_dir):
        """Test loading real KIN MD contacts file."""
        filepath = example_dir / "KIN_MD_contacts.csv"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kin_md(filepath)
        
        assert len(result.interactions) > 0
        assert result.metadata['source_format'] == 'kin_md'
    
    def test_load_real_kif(self, example_dir):
        """Test loading real KIF contacts file."""
        filepath = example_dir / "kif_contacts.csv"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kif(filepath)
        
        assert len(result.interactions) > 0
        assert result.scores.shape[0] > 1  # Multiple frames
        assert result.metadata['source_format'] == 'kif'
        assert result.metadata['scoring_type'] == 'continuous'
    
    def test_auto_detect_real_files(self, example_dir):
        """Test auto-detection works on real files."""
        for filename, expected_format in [
            ("KIN_PDB_contacts.txt", "kin_pdb"),
            ("KIN_MD_contacts.csv", "kin_md"),
            ("kif_contacts.csv", "kif"),
        ]:
            filepath = example_dir / filename
            if not filepath.exists():
                continue
            
            result = load_legacy(filepath)
            assert result.metadata['source_format'] == expected_format
