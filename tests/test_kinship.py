"""Basic tests for KINSHIP package."""

import pytest
import numpy as np
from kinship import Endpoint, MoleculeKind, KINSHIPNetwork, Interaction, InteractionType
from kinship.kin import KINNetwork
from kinship.kif import KIFNetwork


class TestInteraction:
    """Test Interaction class."""
    
    def test_create_interaction(self):
        """Test creating an Interaction."""
        interaction = Interaction(
                          Endpoint.from_residue('ALA', 10, chain='A', part='mc'),
                          Endpoint.from_residue('GLY', 15, chain='A', part='mc'),
                          InteractionType.HBOND,
                          distance=2.8,
                      )
        assert interaction.endpoint1.name == "ALA"
        assert interaction.endpoint1.number == 10
        assert interaction.endpoint2.name == "GLY"
        assert interaction.endpoint2.number == 15
        assert interaction.interaction_type == InteractionType.HBOND
        assert interaction.distance == 2.8
        assert interaction.occupancy == 1.0
    
    def test_interaction_equality(self):
        """Test interaction equality."""
        int1 = Interaction(
                   Endpoint.from_residue('ALA', 10, part='sc'),
                   Endpoint.from_residue('GLY', 15, part='sc'),
                   InteractionType.HBOND,
                   distance=2.8,
               )
        int2 = Interaction(
                   Endpoint.from_residue('ALA', 10, part='sc'),
                   Endpoint.from_residue('GLY', 15, part='sc'),
                   InteractionType.HBOND,
                   distance=2.9,
               )
        assert int1 == int2  # Same residues and type, different distance


class TestEndpoint:
    """Test Endpoint helpers used in place of Interaction residue aliases."""

    def test_from_residue_infers_molecule_kind(self):
        protein = Endpoint.from_residue("ARG", 42, chain="A")
        nucleic = Endpoint.from_residue("DG", 8, chain="B")
        water = Endpoint.from_residue("HOH", 501, chain="W")
        site = Endpoint.from_residue("WCL", 1001, water_info={"cluster_id": 1001})
        assert protein.kind == MoleculeKind.PROTEIN
        assert nucleic.kind == MoleculeKind.NUCLEIC_ACID
        assert water.kind == MoleculeKind.WATER
        assert site.kind == MoleculeKind.WATER_SITE
        assert water.is_water and site.is_water
        assert not protein.is_water

    def test_from_residue_does_not_treat_coordinates_as_water(self):
        residue = Endpoint.from_residue(
            "SER", 10, chain="A", water_info={"coordinate": [1.0, 0.0, 0.0]}
        )
        assert residue.kind == MoleculeKind.PROTEIN
        assert residue.coordinate == (1.0, 0.0, 0.0)
        assert residue.water_info == {}

    def test_node_id_always_has_three_segments(self):
        with_chain = Endpoint.from_residue("ALA", 10, chain="A")
        without_chain = Endpoint.from_residue("ALA", 10)
        assert with_chain.node_id() == "ALA-10-A"
        assert without_chain.node_id() == "ALA-10-"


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
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
                        Interaction(
                Endpoint.from_residue('SER', 20, chain='A', part='sc'),
                Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
        ]
        network.add_structure("1ABC", interactions)
        assert len(network.structures) == 1
        assert "1ABC" in network.structures
    
    def test_find_conserved_interactions(self):
        """Test finding conserved interactions."""
        network = KINNetwork()
        
        # Add 3 structures
        interactions1 = [
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
                        Interaction(
                Endpoint.from_residue('SER', 20, chain='A', part='sc'),
                Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
        ]
        interactions2 = [
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
            # Missing second interaction
        ]
        interactions3 = [
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
                        Interaction(
                Endpoint.from_residue('SER', 20, chain='A', part='sc'),
                Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
        ]
        
        network.add_structure("1ABC", interactions1)
        network.add_structure("2DEF", interactions2)
        network.add_structure("3GHI", interactions3)
        
        # Find conserved (present in at least 66% = 2/3 structures)
        conserved = network.find_conserved_interactions(min_conservation=0.66)
        
        assert len(conserved) >= 1  # At least ALA-GLY should be in all 3
    
    def test_calculate_similarity(self):
        """Test calculating network similarity."""
        network = KINNetwork()
        
        interactions1 = [
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
                        Interaction(
                Endpoint.from_residue('SER', 20, chain='A', part='sc'),
                Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
        ]
        interactions2 = [
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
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
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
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
                                Interaction(
                    Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                    Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                    InteractionType.HBOND,
                ),
            ]
            
            # Add state-specific interaction
            if state == "closed":
                interactions.append(
                                        Interaction(
                        Endpoint.from_residue('SER', 20, chain='A', part='sc'),
                        Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                        InteractionType.HBOND,
                    )
                )
            
            network.add_frame_interactions(interactions, state)
        
        scores = network.calculate_importance_scores()
        assert len(scores) > 0
        assert all(score >= 0 for score in scores.values())


class TestKINSHIPNetwork:
    """Test KINSHIPNetwork class (base extended network)."""
    
    def test_create_kinship_network(self):
        """Test creating a KINSHIPNetwork."""
        network = KINSHIPNetwork(name="TestKINSHIP")
        assert network.name == "TestKINSHIP"
    
    def test_add_interaction(self):
        """Test adding interactions to KINSHIPNetwork."""
        network = KINSHIPNetwork()
        
        interaction = Interaction(
                          Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                          Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                          InteractionType.HBOND,
                      )
        network.add_interaction(interaction)
        
        assert len(network.interactions) == 1
        assert network.interactions[0] == interaction
    
    def test_network_analysis(self):
        """Test basic network analysis."""
        network = KINSHIPNetwork()
        
        interactions = [
                        Interaction(
                Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                InteractionType.HBOND,
            ),
                        Interaction(
                Endpoint.from_residue('SER', 20, chain='A', part='sc'),
                Endpoint.from_residue('ASP', 25, chain='A', part='sc'),
                InteractionType.SALT_BRIDGE,
            ),
        ]
        network.add_interactions(interactions)
        
        analysis = network.analyze()
        
        assert analysis['n_interactions'] == 2
        assert analysis['n_residues'] == 4
        assert 'interaction_types' in analysis
    
    def test_get_residues(self):
        """Test getting residues from network."""
        network = KINSHIPNetwork()
        
        interaction = Interaction(
                          Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                          Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                          InteractionType.HBOND,
                      )
        network.add_interaction(interaction)
        
        residues = network.get_residues()
        assert "ALA-10-A" in residues
        assert "GLY-15-A" in residues
    
    def test_to_dataframe(self):
        """Test converting network to DataFrame."""
        network = KINSHIPNetwork()
        
        interaction = Interaction(
                          Endpoint.from_residue('ALA', 10, chain='A', part='sc'),
                          Endpoint.from_residue('GLY', 15, chain='A', part='sc'),
                          InteractionType.HBOND,
                      )
        network.add_interaction(interaction)
        
        df = network.to_dataframe()
        
        assert len(df) == 1
        assert df.iloc[0]['res1_name'] == "ALA"
        assert df.iloc[0]['res2_name'] == "GLY"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
