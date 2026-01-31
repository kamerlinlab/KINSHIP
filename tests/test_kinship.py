"""Basic tests for KINSHIP package."""

import pytest
import numpy as np
from kinship import KINSHIPNetwork, Interaction
from kinship.kin import KINNetwork
from kinship.kif import KIFNetwork


class TestInteraction:
    """Test Interaction class."""
    
    def test_create_interaction(self):
        """Test creating an Interaction."""
        interaction = Interaction(
            residue1="ALA-10-A",
            residue2="GLY-15-A",
            interaction_type="hydrogen_bond",
            distance=2.8
        )
        assert interaction.residue1 == "ALA-10-A"
        assert interaction.residue2 == "GLY-15-A"
        assert interaction.interaction_type == "hydrogen_bond"
        assert interaction.distance == 2.8
        assert interaction.frequency == 1.0
    
    def test_interaction_equality(self):
        """Test interaction equality."""
        int1 = Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8)
        int2 = Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.9)
        assert int1 == int2  # Same residues and type, different distance


class TestKINNetwork:
    """Test KINNetwork class."""
    
    def test_create_kin_network(self):
        """Test creating a KINNetwork."""
        network = KINNetwork(name="TestKIN")
        assert network.name == "TestKIN"
        assert len(network.structures) == 0
    
    def test_add_structure(self):
        """Test adding structures."""
        network = KINNetwork()
        interactions = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
        ]
        network.add_structure("1ABC", interactions)
        assert len(network.structures) == 1
        assert "1ABC" in network.structures
    
    def test_find_conserved_interactions(self):
        """Test finding conserved interactions."""
        network = KINNetwork()
        
        # Add 3 structures
        interactions1 = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
        ]
        interactions2 = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.7),
            # Missing second interaction
        ]
        interactions3 = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.9),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 3.0),
        ]
        
        network.add_structure("1ABC", interactions1)
        network.add_structure("2DEF", interactions2)
        network.add_structure("3GHI", interactions3)
        
        # Find conserved (present in at least 66% = 2/3 structures)
        conserved = network.find_conserved_interactions(min_conservation=0.66)
        
        assert len(conserved) == 2  # Both interactions present in 2+ structures
    
    def test_calculate_similarity(self):
        """Test calculating network similarity."""
        network = KINNetwork()
        
        interactions1 = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
        ]
        interactions2 = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.7),
        ]
        
        network.add_structure("1ABC", interactions1)
        network.add_structure("2DEF", interactions2)
        
        similarity = network.calculate_network_similarity("1ABC", "2DEF")
        assert 0 <= similarity <= 1


class TestKIFNetwork:
    """Test KIFNetwork class."""
    
    def test_create_kif_network(self):
        """Test creating a KIFNetwork."""
        network = KIFNetwork(name="TestKIF")
        assert network.name == "TestKIF"
        assert network.target_values is None
    
    def test_add_frame_interactions(self):
        """Test adding frame interactions."""
        network = KIFNetwork()
        network.set_target_type("continuous")
        
        interactions = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
        ]
        
        network.add_frame_interactions(interactions, 5.0)
        
        assert len(network.frame_interactions) == 1
        assert network.target_values is not None
        assert len(network.target_values) == 1
    
    def test_calculate_importance_scores(self):
        """Test calculating importance scores."""
        network = KIFNetwork()
        network.set_target_type("categorical")
        
        # Add frames with state-specific interactions
        for i in range(20):
            state = "open" if i < 10 else "closed"
            interactions = [
                Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
            ]
            
            # Add state-specific interaction
            if state == "closed":
                interactions.append(
                    Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9)
                )
            
            network.add_frame_interactions(interactions, state)
        
        scores = network.calculate_importance_scores()
        assert len(scores) > 0
        assert all(score >= 0 for score in scores.values())


class TestKINSHIPNetwork:
    """Test KINSHIPNetwork class."""
    
    def test_create_kinship_network(self):
        """Test creating a KINSHIPNetwork."""
        network = KINSHIPNetwork(name="TestKINSHIP", use_kin=True, use_kif=True)
        assert network.name == "TestKINSHIP"
        assert network.use_kin is True
        assert network.use_kif is True
        assert network.kin_network is not None
        assert network.kif_network is not None
    
    def test_kin_only_network(self):
        """Test KIN-only configuration."""
        network = KINSHIPNetwork(use_kin=True, use_kif=False)
        assert network.kin_network is not None
        assert network.kif_network is None
        
        # Should be able to use KIN methods
        interactions = [Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8)]
        network.add_structure("1ABC", interactions)
        
        # Should raise error for KIF methods
        with pytest.raises(RuntimeError):
            network.add_frame_interactions(interactions, 5.0)
    
    def test_kif_only_network(self):
        """Test KIF-only configuration."""
        network = KINSHIPNetwork(use_kin=False, use_kif=True)
        assert network.kin_network is None
        assert network.kif_network is not None
        
        # Should be able to use KIF methods
        network.set_target_type("continuous")
        interactions = [Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8)]
        network.add_frame_interactions(interactions, 5.0)
        
        # Should raise error for KIN methods
        with pytest.raises(RuntimeError):
            network.add_structure("1ABC", interactions)
    
    def test_both_capabilities(self):
        """Test using both KIN and KIF."""
        network = KINSHIPNetwork(use_kin=True, use_kif=True)
        
        # Use KIN
        kin_interactions = [Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8)]
        network.add_structure("1ABC", kin_interactions)
        
        # Use KIF
        network.set_target_type("continuous")
        kif_interactions = [Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9)]
        network.add_frame_interactions(kif_interactions, 5.0)
        
        # Both should work
        assert len(network.kin_network.structures) == 1
        assert len(network.kif_network.frame_interactions) == 1
    
    def test_analyze(self):
        """Test combined analysis."""
        network = KINSHIPNetwork(use_kin=True, use_kif=True)
        
        # Add some data
        network.add_structure("1ABC", [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8)
        ])
        
        network.set_target_type("continuous")
        network.add_frame_interactions([
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9)
        ], 5.0)
        
        results = network.analyze()
        
        assert 'kin_analysis' in results
        assert 'kif_analysis' in results
        assert results['use_kin'] is True
        assert results['use_kif'] is True
    
    def test_get_network(self):
        """Test getting specific network component."""
        network = KINSHIPNetwork(use_kin=True, use_kif=True)
        
        kin = network.get_network('kin')
        assert isinstance(kin, KINNetwork)
        
        kif = network.get_network('kif')
        assert isinstance(kif, KIFNetwork)
        
        with pytest.raises(ValueError):
            network.get_network('invalid')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
