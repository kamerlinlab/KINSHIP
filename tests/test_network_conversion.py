"""
Tests for ContactResult to network conversion.
"""

import pytest
import numpy as np
from pathlib import Path

from kinship.contacts import load_kin_pdb, load_kif
from kinship.core import ContactResult
from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint
from kinship.core.interaction_types import InteractionType
from kinship.core.interaction_network import InteractionNetwork
from kinship.kif.kif_network import KIFNetwork
from kinship.kin.kin_network import KINNetwork
from kinship.watcon.analysis import classify_edge
from kinship.watcon.watcon_network import WatConNetwork


class TestToKinNetwork:
    """Tests for KINNetwork.from_result()."""
    
    @pytest.fixture
    def sample_result(self):
        """Create a sample ContactResult for testing."""
        import pandas as pd
        
        interactions = [
                        Interaction(
                Endpoint.from_residue('ALA', 1, chain='A', part='mc'),
                Endpoint.from_residue('GLY', 5, chain='A', part='mc'),
                InteractionType.HBOND,
                distance=2.8,
            ),
                        Interaction(
                Endpoint.from_residue('LYS', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLU', 20, chain='A', part='sc'),
                InteractionType.SALT_BRIDGE,
                distance=3.5,
            ),
                        Interaction(
                Endpoint.from_residue('LEU', 15, chain='A', part='sc'),
                Endpoint.from_residue('VAL', 25, chain='A', part='sc'),
                InteractionType.HYDROPHOBIC,
                distance=4.0,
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
    
    def test_to_kin_network_basic(self, sample_result):
        """Test basic conversion to network."""
        network = KINNetwork.from_result(sample_result)
        
        assert isinstance(network, InteractionNetwork)
        assert len(network.interactions) == 3
        assert len(network.get_residues()) == 6
    
    def test_to_kin_network_with_name(self, sample_result):
        """Test network naming."""
        network = KINNetwork.from_result(sample_result, name="MyNetwork")
        assert network.name == "MyNetwork"
    
    def test_to_kin_network_default_name(self, sample_result):
        """Test default name from source file."""
        network = KINNetwork.from_result(sample_result)
        assert network.name == "test"  # From "test.pdb"
    
    def test_to_kin_network_preserves_interaction_types(self, sample_result):
        """Test that interaction types are preserved."""
        network = KINNetwork.from_result(sample_result)
        types = {i.interaction_type for i in network.interactions}
        
        assert "hbond" in types
        assert "saltbridge" in types
        assert "hydrophobic" in types
    
    def test_to_kin_network_residue_format(self, sample_result):
        """Test residue identifier format."""
        network = KINNetwork.from_result(sample_result)
        residues = network.get_residues()
        
        # Should be in format "NAME-NUM-CHAIN"
        assert "ALA-1-A" in residues
        assert "GLY-5-A" in residues
        assert "LYS-10-A" in residues
    
    def test_to_kin_network_metadata(self, sample_result):
        """Test metadata is transferred."""
        network = KINNetwork.from_result(sample_result)
        
        assert network.metadata['source_file'] == "test.pdb"
        assert network.metadata['scoring_type'] == "binary"
        assert network.metadata['n_frames'] == 3
    
    def test_to_kin_network_analyze(self, sample_result):
        """Test network analysis works."""
        network = KINNetwork.from_result(sample_result)
        analysis = network.analyze()
        
        assert analysis['n_interactions'] == 3
        assert analysis['n_residues'] == 6
        assert 'interaction_types' in analysis
    
    def test_to_kin_network_get_contacts(self, sample_result):
        """Test querying contacts for a residue."""
        network = KINNetwork.from_result(sample_result)
        contacts = network.get_residue_contacts("ALA-1-A")
        
        assert len(contacts) == 1
        assert contacts[0].endpoint2.name == "GLY"
        assert contacts[0].endpoint2.number == 5
    
    def test_to_kin_network_get_partners(self, sample_result):
        """Test getting contact partners."""
        network = KINNetwork.from_result(sample_result)
        partners = network.get_contact_partners("ALA-1-A")
        
        assert len(partners) == 1
        assert "GLY-5-A" in partners


class TestToKifNetwork:
    """Tests for KIFNetwork.from_result()."""
    
    @pytest.fixture
    def trajectory_result(self):
        """Create a multi-frame ContactResult."""
        import pandas as pd
        
        interactions = [
                        Interaction(
                Endpoint.from_residue('ALA', 1, chain='A', part='mc'),
                Endpoint.from_residue('GLY', 5, chain='A', part='mc'),
                InteractionType.HBOND,
                distance=2.8,
            ),
                        Interaction(
                Endpoint.from_residue('LYS', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLU', 20, chain='A', part='sc'),
                InteractionType.SALT_BRIDGE,
                distance=3.5,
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
        kif = KIFNetwork.from_result(trajectory_result, target_values=target)
        
        assert isinstance(kif, KIFNetwork)
        assert len(kif.frame_interactions) == 10
        assert len(kif.target_values) == 10
    
    def test_to_kif_network_with_name(self, trajectory_result):
        """Test network naming."""
        target = np.random.randn(10)
        kif = KIFNetwork.from_result(trajectory_result, target_values=target, name="MyKIF")
        
        assert kif.name == "MyKIF"
    
    def test_to_kif_network_frame_interactions(self, trajectory_result):
        """Test that frames contain interactions."""
        target = np.random.randn(10)
        kif = KIFNetwork.from_result(trajectory_result, target_values=target)
        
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
        kif = KIFNetwork.from_result(trajectory_result, target_values=target)
        
        np.testing.assert_array_equal(kif.target_values, target)
    
    def test_to_kif_network_metadata(self, trajectory_result):
        """Test metadata is transferred."""
        target = np.random.randn(10)
        kif = KIFNetwork.from_result(trajectory_result, target_values=target)
        
        assert kif.metadata['source_file'] == "trajectory.dcd"
        assert kif.metadata['scoring_type'] == "sigmoid"


class TestToWatConNetwork:
    """Tests for individual-water and clustered-water network conversion."""

    @pytest.fixture
    def individual_water_result(self):
        """Create contacts containing protein-water and water-water edges."""
        import pandas as pd

        interactions = [
                        Interaction(
                Endpoint.from_residue('SER', 10, chain='A', part='sc'),
                Endpoint.from_residue('HOH', 501, chain='W', part='sc', water_info={'water_id': 501}),
                InteractionType.HBOND,
                distance=2.8,
            ),
                        Interaction(
                Endpoint.from_residue('HOH', 501, chain='W', part='sc', water_info={'water_id': 501}),
                Endpoint.from_residue('HOH', 502, chain='W', part='sc', water_info={'water_id': 502}),
                InteractionType.HBOND,
                distance=2.9,
            ),
        ]
        scores = pd.DataFrame({
            "ser10-water501": [1.0, 0.0, 1.0],
            "water501-water502": [0.0, 1.0, 0.0],
        })
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="binary",
            source_file="individual_waters.dcd",
        )

    @pytest.fixture
    def clustered_water_result(self):
        """Create contacts containing protein-cluster and cluster-cluster edges."""
        import pandas as pd

        interactions = [
                        Interaction(
                Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                Endpoint.from_residue('WCL', 1001, chain='W', part='sc', water_info={'site_id': 1001}),
                InteractionType.HBOND,
                distance=2.7,
            ),
                        Interaction(
                Endpoint.from_residue('WCL', 1001, chain='W', part='sc', water_info={'site_id': 1001}),
                Endpoint.from_residue('WCL', 1002, chain='W', part='sc', water_info={'site_id': 1002}),
                InteractionType.HBOND,
                distance=2.9,
            ),
        ]
        scores = pd.DataFrame({
            "asp25-cluster1001": [1.0, 1.0, 1.0, 0.0],
            "cluster1001-cluster1002": [1.0, 0.0, 1.0, 0.0],
        })
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="binary",
            source_file="clustered_waters.dcd",
        )

    def test_individual_waters_are_preserved(self, individual_water_result):
        network = WatConNetwork.from_result(individual_water_result)

        assert isinstance(network, WatConNetwork)
        assert len(network.interactions) == 2
        assert network.interactions[0].endpoint2.name == "HOH"
        assert network.interactions[0].endpoint2.water_info == {"water_id": 501}
        assert network.interactions[1].endpoint1.water_info == {"water_id": 501}
        assert network.interactions[1].endpoint2.water_info == {"water_id": 502}

    def test_individual_water_occupancies_are_copied(self, individual_water_result):
        network = WatConNetwork.from_result(individual_water_result)

        assert network.interactions[0].occupancy == pytest.approx(2 / 3)
        assert network.interactions[1].occupancy == pytest.approx(1 / 3)

    def test_water_sites_are_preserved(self, clustered_water_result):
        network = WatConNetwork.from_result(clustered_water_result, name="ClusterNetwork")

        assert network.name == "ClusterNetwork"
        assert [interaction.endpoint2.name for interaction in network.interactions] == ["WCL", "WCL"]
        assert network.interactions[0].endpoint2.water_info == {"site_id": 1001}
        assert network.interactions[1].endpoint1.water_info == {"site_id": 1001}
        assert network.interactions[1].endpoint2.water_info == {"site_id": 1002}
        assert network.interactions[0].occupancy == pytest.approx(0.75)
        assert network.interactions[1].occupancy == pytest.approx(0.5)

    def test_watcon_metadata_is_copied(self, clustered_water_result):
        network = WatConNetwork.from_result(clustered_water_result)

        assert network.name == "clustered_waters"
        assert network.metadata == {
            "source_file": "clustered_waters.dcd",
            "scoring_type": "binary",
            "n_frames": 4,
        }

    def test_cluster_is_treated_as_water_in_edge_classification(self, clustered_water_result):
        network = WatConNetwork.from_result(clustered_water_result)

        assert classify_edge(network.interactions[0]) == "water-macromolecule"

    def test_contact_result_compatibility_method(self, individual_water_result):
        network = WatConNetwork.from_result(individual_water_result)

        assert isinstance(network, WatConNetwork)
        assert len(network.interactions) == 2


class TestNetworkWithRealFiles:
    """Tests using actual example files."""
    
    @pytest.fixture
    def example_dir(self):
        return Path(__file__).resolve().parents[1] / "kin_kif_examples"
    
    def test_kin_pdb_to_kin_network(self, example_dir):
        """Test loading KIN PDB and converting to network."""
        filepath = example_dir / "KIN_PDB_contacts.txt"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kin_pdb(filepath)
        network = KINNetwork.from_result(result)
        
        assert len(network.interactions) > 0
        assert len(network.get_residues()) > 0
        
        # Test analysis
        analysis = network.analyze()
        assert analysis['n_interactions'] == len(result.interactions)
    
    def test_kif_to_kin_network(self, example_dir):
        """Test loading KIF and converting to simple network."""
        filepath = example_dir / "kif_contacts.csv"
        if not filepath.exists():
            pytest.skip("Example file not found")
        
        result = load_kif(filepath)
        network = KINNetwork.from_result(result)
        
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
        kif = KIFNetwork.from_result(result, target_values=target)
        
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
        
        from kinship.core.interaction_network import InteractionNetwork, Interaction
        
        network = InteractionNetwork(name="test")
        network.add_interaction(Interaction(
                                    Endpoint.from_residue('ALA', 1, chain='A', part='sc'),
                                    Endpoint.from_residue('GLY', 5, chain='A', part='sc'),
                                    InteractionType.HBOND,
                                    distance=2.8,
                                    occupancy=0.8,
                                ))
        network.add_interaction(Interaction(
                                    Endpoint.from_residue('ALA', 1, chain='A', part='sc'),
                                    Endpoint.from_residue('VAL', 10, chain='A', part='sc'),
                                    InteractionType.HYDROPHOBIC,
                                    distance=4.0,
                                    occupancy=0.5,
                                ))
        
        G = network.to_networkx()
        
        assert len(G.nodes()) == 3
        assert len(G.edges()) == 2
        
        # Check edge attributes
        edge_data = G.get_edge_data("ALA-1-A", "GLY-5-A")
        assert edge_data['interaction_type'] == "hbond"
        assert edge_data['weight'] == 0.8


class TestContactAnalyzerIntegration:
    """Integration tests for ContactAnalyzer with network conversion."""
    
    @pytest.fixture
    def test_pdb_file(self):
        """Get the path to test PDB file."""
        test_file = Path(__file__).parent / "1XTS_with_H.pdb"
        if not test_file.exists():
            pytest.skip("Test PDB file not found")
        return test_file
    
    def test_binary_scoring_to_kin_network(self, test_pdb_file):
        """Test analyzing with binary scoring and converting to KINNetwork."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        from kinship.kin import KINNetwork
        
        # Analyze a single frame to get discrete contact results
        analyzer = ContactAnalyzer(scoring='binary')
        result = analyzer.analyze(str(test_pdb_file))
        
        # Verify interactions were detected
        assert len(result.interactions) > 0, "No interactions detected in test file"
        assert result.n_frames == 1
        
        # Convert to KINNetwork
        kin_network = KINNetwork.from_result(result, name="test_kin")
        
        assert isinstance(kin_network, KINNetwork)
        assert len(kin_network.interactions) > 0
        assert kin_network.name == "test_kin"
    
    def test_binary_scoring_network_residues(self, test_pdb_file):
        """Test that residue information is preserved in network."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        
        analyzer = ContactAnalyzer(scoring='binary')
        result = analyzer.analyze(str(test_pdb_file))
        kin_network = KINNetwork.from_result(result)
        
        residues = kin_network.get_residues()
        assert len(residues) > 0, "Network has no residues"
        
        # Check residue format (should be NAME-NUM-CHAIN)
        for residue in residues:
            parts = residue.split('-')
            assert len(parts) == 3, f"Invalid residue format: {residue}"
            assert parts[2].strip(), "Missing chain ID"
    
    def test_binary_scoring_to_dataframe(self, test_pdb_file):
        """Test converting network to DataFrame."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        
        analyzer = ContactAnalyzer(scoring='binary')
        result = analyzer.analyze(str(test_pdb_file))
        kin_network = KINNetwork.from_result(result)
        
        df = kin_network.to_dataframe()
        
        # Check DataFrame structure
        assert len(df) > 0, "DataFrame is empty"
        assert 'res1_name' in df.columns
        assert 'res2_name' in df.columns
    
    def test_sigmoid_scoring_to_kif_network(self, test_pdb_file):
        """Test analyzing with sigmoid scoring for potential trajectory analysis."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        from kinship.kif import KIFNetwork
        
        analyzer = ContactAnalyzer(scoring='sigmoid')
        result = analyzer.analyze(str(test_pdb_file))
        
        # Create synthetic target values
        n_frames = result.n_frames
        target_values = np.linspace(0.5, 2.5, n_frames)
        
        # Convert to KIFNetwork
        kif_network = KIFNetwork.from_result(result, 
            target_values=target_values,
            name="test_kif"
        )
        
        assert isinstance(kif_network, KIFNetwork)
        assert len(kif_network.frame_interactions) == n_frames
        assert kif_network.name == "test_kif"
        assert len(kif_network.target_values) == n_frames
    
    def test_sigmoid_scoring_target_values(self, test_pdb_file):
        """Test that target values are properly stored in KIF network."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        
        analyzer = ContactAnalyzer(scoring='sigmoid')
        result = analyzer.analyze(str(test_pdb_file))
        
        n_frames = result.n_frames
        target_values = np.linspace(0.5, 2.5, n_frames)
        
        kif_network = KIFNetwork.from_result(result, target_values=target_values)
        
        # Verify target values
        np.testing.assert_array_almost_equal(
            kif_network.target_values,
            target_values,
            decimal=5
        )
        assert kif_network.target_values.min() >= 0.5
        assert kif_network.target_values.max() <= 2.5
    
    def test_sigmoid_scoring_to_dataframe(self, test_pdb_file):
        """Test converting KIF network to DataFrame."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        
        analyzer = ContactAnalyzer(scoring='sigmoid')
        result = analyzer.analyze(str(test_pdb_file))
        
        n_frames = result.n_frames
        target_values = np.random.randn(n_frames)
        
        kif_network = KIFNetwork.from_result(result, target_values=target_values)
        df = kif_network.to_dataframe()
        
        assert len(df) > 0, "DataFrame is empty"
        # Should have interaction info columns
        assert len(df.columns) > 0


class TestNetworkAnalysisWorkflow:
    """Test complete workflow: analyze -> convert -> analyze network."""
    
    @pytest.fixture
    def test_pdb_file(self):
        """Get the path to test PDB file."""
        test_file = Path(__file__).parent / "1XTS_with_H.pdb"
        if not test_file.exists():
            pytest.skip("Test PDB file not found")
        return test_file
    
    def test_complete_kin_analysis_workflow(self, test_pdb_file):
        """Test complete workflow: analyze PDB -> KINNetwork -> analyze."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        from kinship.kin import KINNetwork
        
        # Step 1: Analyze structure
        analyzer = ContactAnalyzer(scoring='binary')
        result = analyzer.analyze(str(test_pdb_file))
        assert len(result.interactions) > 0
        
        # Step 2: Convert to network
        network = KINNetwork.from_result(result, name="workflow_test")
        assert isinstance(network, KINNetwork)
        
        # Step 3: Analyze network
        analysis = network.analyze()
        assert 'n_interactions' in analysis
        assert analysis['n_interactions'] == len(result.interactions)
        
        # Step 4: Query network
        residues = network.get_residues()
        assert len(residues) > 0
        
        if len(residues) > 0:
            first_residue = residues[0]
            contacts = network.get_residue_contacts(first_residue)
            # At least one residue should have contacts
            assert isinstance(contacts, list)
    
    def test_interaction_type_detection(self, test_pdb_file):
        """Test that various interaction types are detected."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        
        analyzer = ContactAnalyzer(scoring='binary')
        result = analyzer.analyze(str(test_pdb_file))
        
        # Get interaction types from interactions
        interaction_types = {
            str(interaction.interaction_type)
            for interaction in result.interactions
        }
        
        # Should have detected at least one interaction type
        assert len(interaction_types) > 0, "No interaction types detected"
    
    def test_network_metadata_preservation(self, test_pdb_file):
        """Test that metadata is preserved through conversion."""
        from kinship.contacts.contact_analyzer import ContactAnalyzer
        
        analyzer = ContactAnalyzer(scoring='binary')
        result = analyzer.analyze(str(test_pdb_file))
        network = KINNetwork.from_result(result)
        
        # Check metadata
        assert 'source_file' in network.metadata
        assert 'n_frames' in network.metadata
        assert network.metadata['n_frames'] == result.n_frames
