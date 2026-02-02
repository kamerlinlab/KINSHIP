"""
Tests for ContactResult to network conversion.
"""

import pytest
import numpy as np
from pathlib import Path

from kinship.contacts import load_kin_pdb, load_kif, ContactResult
from kinship.contacts.detectors.base import DetectedInteraction
from kinship.contacts.interaction_types import InteractionType
from kinship.core.simple_network import SimpleInteractionNetwork
from kinship.kif.kif_network import KIFNetwork


class TestToNetwork:
    """Tests for ContactResult.to_network() method."""
    
    @pytest.fixture
    def sample_result(self):
        """Create a sample ContactResult for testing."""
        import pandas as pd
        
        interactions = [
            DetectedInteraction(
                res1_name="ALA", res1_num=1,
                res2_name="GLY", res2_num=5,
                interaction_type=InteractionType.HBOND,
                res1_part="mc", res2_part="mc",
                distance=2.8, chain1="A", chain2="A",
            ),
            DetectedInteraction(
                res1_name="LYS", res1_num=10,
                res2_name="GLU", res2_num=20,
                interaction_type=InteractionType.SALT_BRIDGE,
                res1_part="sc", res2_part="sc",
                distance=3.5, chain1="A", chain2="A",
            ),
            DetectedInteraction(
                res1_name="LEU", res1_num=15,
                res2_name="VAL", res2_num=25,
                interaction_type=InteractionType.HYDROPHOBIC,
                res1_part="sc", res2_part="sc",
                distance=4.0, chain1="A", chain2="A",
            ),
        ]
        
        scores = pd.DataFrame({
            "col1": [1.0, 0.0, 1.0],
            "col2": [1.0, 1.0, 1.0],
            "col3": [1.0, 1.0, 0.0],
        })
        
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="binary",
            source_file="test.pdb",
        )
    
    def test_to_network_basic(self, sample_result):
        """Test basic conversion to network."""
        network = sample_result.to_network()
        
        assert isinstance(network, SimpleInteractionNetwork)
        assert len(network.interactions) == 3
        assert len(network.get_residues()) == 6
    
    def test_to_network_with_name(self, sample_result):
        """Test network naming."""
        network = sample_result.to_network(name="MyNetwork")
        assert network.name == "MyNetwork"
    
    def test_to_network_default_name(self, sample_result):
        """Test default name from source file."""
        network = sample_result.to_network()
        assert network.name == "test"  # From "test.pdb"
    
    def test_to_network_preserves_interaction_types(self, sample_result):
        """Test that interaction types are preserved."""
        network = sample_result.to_network()
        types = {i.interaction_type for i in network.interactions}
        
        assert "hbond" in types
        assert "saltbridge" in types
        assert "hydrophobic" in types
    
    def test_to_network_residue_format(self, sample_result):
        """Test residue identifier format."""
        network = sample_result.to_network()
        residues = network.get_residues()
        
        # Should be in format "NAME-NUM-CHAIN"
        assert "ALA-1-A" in residues
        assert "GLY-5-A" in residues
        assert "LYS-10-A" in residues
    
    def test_to_network_metadata(self, sample_result):
        """Test metadata is transferred."""
        network = sample_result.to_network()
        
        assert network.metadata['source_file'] == "test.pdb"
        assert network.metadata['scoring_type'] == "binary"
        assert network.metadata['n_frames'] == 3
    
    def test_to_network_analyze(self, sample_result):
        """Test network analysis works."""
        network = sample_result.to_network()
        analysis = network.analyze()
        
        assert analysis['n_interactions'] == 3
        assert analysis['n_residues'] == 6
        assert 'interaction_types' in analysis
    
    def test_to_network_get_contacts(self, sample_result):
        """Test querying contacts for a residue."""
        network = sample_result.to_network()
        contacts = network.get_residue_contacts("ALA-1-A")
        
        assert len(contacts) == 1
        assert contacts[0].residue2 == "GLY-5-A"
    
    def test_to_network_get_partners(self, sample_result):
        """Test getting contact partners."""
        network = sample_result.to_network()
        partners = network.get_contact_partners("ALA-1-A")
        
        assert len(partners) == 1
        assert "GLY-5-A" in partners


class TestToKifNetwork:
    """Tests for ContactResult.to_kif_network() method."""
    
    @pytest.fixture
    def trajectory_result(self):
        """Create a multi-frame ContactResult."""
        import pandas as pd
        
        interactions = [
            DetectedInteraction(
                res1_name="ALA", res1_num=1,
                res2_name="GLY", res2_num=5,
                interaction_type=InteractionType.HBOND,
                res1_part="mc", res2_part="mc",
                distance=2.8, chain1="A", chain2="A",
            ),
            DetectedInteraction(
                res1_name="LYS", res1_num=10,
                res2_name="GLU", res2_num=20,
                interaction_type=InteractionType.SALT_BRIDGE,
                res1_part="sc", res2_part="sc",
                distance=3.5, chain1="A", chain2="A",
            ),
        ]
        
        # 10 frames with varying scores
        np.random.seed(42)
        scores = pd.DataFrame({
            "col1": np.random.rand(10) * 5,
            "col2": np.random.rand(10) * 5,
        })
        
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="sigmoid",
            source_file="trajectory.dcd",
        )
    
    def test_to_kif_network_basic(self, trajectory_result):
        """Test basic conversion to KIF network."""
        target = np.random.randn(10)
        kif = trajectory_result.to_kif_network(target_values=target)
        
        assert isinstance(kif, KIFNetwork)
        assert len(kif.frame_interactions) == 10
        assert len(kif.target_values) == 10
    
    def test_to_kif_network_with_name(self, trajectory_result):
        """Test network naming."""
        target = np.random.randn(10)
        kif = trajectory_result.to_kif_network(target_values=target, name="MyKIF")
        
        assert kif.name == "MyKIF"
    
    def test_to_kif_network_frame_interactions(self, trajectory_result):
        """Test that frames contain interactions."""
        target = np.random.randn(10)
        kif = trajectory_result.to_kif_network(target_values=target)
        
        # Each frame should have some interactions (scores are > 0)
        for frame in kif.frame_interactions:
            # At least some frames should have interactions
            pass  # Just checking it doesn't crash
        
        # At least one frame should have interactions
        total_interactions = sum(len(f) for f in kif.frame_interactions)
        assert total_interactions > 0
    
    def test_to_kif_network_target_values(self, trajectory_result):
        """Test target values are set."""
        target = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        kif = trajectory_result.to_kif_network(target_values=target)
        
        np.testing.assert_array_equal(kif.target_values, target)
    
    def test_to_kif_network_metadata(self, trajectory_result):
        """Test metadata is transferred."""
        target = np.random.randn(10)
        kif = trajectory_result.to_kif_network(target_values=target)
        
        assert kif.metadata['source_file'] == "trajectory.dcd"
        assert kif.metadata['scoring_type'] == "sigmoid"


class TestNetworkWithRealFiles:
    """Tests using actual example files."""
    
    @pytest.fixture
    def example_dir(self):
        return Path("/Users/dyehorova3/KINSHIP/kin_kif_examples")
    
    def test_kin_pdb_to_network(self, example_dir):
        """Test loading KIN PDB and converting to network."""
        filepath = example_dir / "KIN_PDB_contacts.txt"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kin_pdb(filepath)
        network = result.to_network()
        
        assert len(network.interactions) > 0
        assert len(network.get_residues()) > 0
        
        # Test analysis
        analysis = network.analyze()
        assert analysis['n_interactions'] == len(result.interactions)
    
    def test_kif_to_network(self, example_dir):
        """Test loading KIF and converting to simple network."""
        filepath = example_dir / "kif_contacts.csv"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kif(filepath)
        network = result.to_network()
        
        assert len(network.interactions) > 0
        
        # Can analyze
        analysis = network.analyze()
        assert 'interaction_types' in analysis
    
    def test_kif_to_kif_network(self, example_dir):
        """Test loading KIF and converting to KIF network."""
        filepath = example_dir / "kif_contacts.csv"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kif(filepath)
        
        # Create synthetic target values
        target = np.random.randn(result.n_frames)
        kif = result.to_kif_network(target_values=target)
        
        assert len(kif.frame_interactions) == result.n_frames
        assert len(kif.target_values) == result.n_frames
        
        # Calculate frequencies
        freqs = kif.calculate_interaction_frequencies()
        assert len(freqs) > 0


class TestNetworkXConversion:
    """Tests for NetworkX conversion."""
    
    def test_to_networkx(self):
        """Test conversion to NetworkX graph."""
        pytest.importorskip("networkx")
        
        from kinship.core.simple_network import SimpleInteractionNetwork
        from kinship.core.interaction_network import Interaction
        
        network = SimpleInteractionNetwork(name="test")
        network.add_interaction(Interaction(
            residue1="ALA-1-A",
            residue2="GLY-5-A",
            interaction_type="hbond",
            distance=2.8,
            frequency=0.8,
        ))
        network.add_interaction(Interaction(
            residue1="ALA-1-A",
            residue2="VAL-10-A",
            interaction_type="hydrophobic",
            distance=4.0,
            frequency=0.5,
        ))
        
        G = network.to_networkx()
        
        assert len(G.nodes()) == 3
        assert len(G.edges()) == 2
        
        # Check edge attributes
        edge_data = G.get_edge_data("ALA-1-A", "GLY-5-A")
        assert edge_data['interaction_type'] == "hbond"
        assert edge_data['weight'] == 0.8
