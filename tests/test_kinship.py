"""Basic tests for KINSHIP package."""

import pytest
import numpy as np
from kinship import Endpoint, MoleculeKind, InteractionNetwork, Interaction, InteractionType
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
        site = Endpoint.from_residue("WCL", 1001, water_info={"site_id": 1001})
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


def _residue_contact(name1, number1, name2, number2, kind=InteractionType.HBOND):
    return Interaction(
        Endpoint.from_residue(name1, number1, chain='A', part='sc'),
        Endpoint.from_residue(name2, number2, chain='A', part='sc'),
        kind,
    )


@pytest.fixture
def aligned_kin():
    """Two homologs numbered from 101 and 201. b has a gap at a's ASP (column 3).

    Columns: ALA=1, CYS=2, ASP=3 (a only), GLU=4, PHE=5.
    """
    from kinship.alignment.msa import MultipleSequenceAlignment

    kin = KINNetwork("family")
    kin.add_structure("a", [
        _residue_contact('ALA', 101, 'GLU', 104),
        _residue_contact('CYS', 102, 'PHE', 105, InteractionType.HYDROPHOBIC),
        _residue_contact('ALA', 101, 'ASP', 103),
        _residue_contact('CYS', 102, 'GLU', 104),
    ])
    kin.add_structure("b", [
        _residue_contact('ALA', 201, 'GLU', 203, InteractionType.VDW),
        _residue_contact('CYS', 202, 'PHE', 204, InteractionType.HYDROPHOBIC),
    ])
    return kin.align(
        msa=MultipleSequenceAlignment(sequences={"a": "ACDEF", "b": "AC-EF"}),
        residue_maps={
            "a": {1: ('ALA', 101), 2: ('CYS', 102), 3: ('ASP', 103), 4: ('GLU', 104), 5: ('PHE', 105)},
            "b": {1: ('ALA', 201), 2: ('CYS', 202), 3: ('GLU', 203), 4: ('PHE', 204)},
        },
    )


def _numbers(interactions):
    return {(i.endpoint1.number, i.endpoint2.number) for i in interactions}


class TestAlignedKINNetwork:
    """KINNetwork matching contacts by MSA column."""

    def test_shared_contacts_match_columns_whatever_the_type(self, aligned_kin):
        shared = {(c.msa_pos1, c.msa_pos2): c for c in aligned_kin.shared_contacts(min_structures=2)}
        assert set(shared) == {(1, 4), (2, 5)}
        assert shared[(1, 4)].interaction_types == {"a": "hbond", "b": "vdw"}
        assert shared[(1, 4)].pdb_positions == {"a": (101, 104), "b": (201, 203)}
        assert shared[(1, 4)].conservation_score == 1.0

    def test_conserved_interactions_use_the_requested_numbering(self, aligned_kin):
        in_b = aligned_kin.find_conserved_interactions(1.0, structure="b")
        assert _numbers(in_b) == {(201, 203), (202, 204)}
        assert not any(i.metadata["projected"] for i in in_b)
        assert _numbers(aligned_kin.find_conserved_interactions(1.0, structure="a")) == {
            (101, 104), (102, 105),
        }

    def test_contacts_missing_from_a_structure_are_projected_or_dropped(self, aligned_kin):
        in_b = aligned_kin.find_conserved_interactions(0.5, structure="b")
        projected = [i for i in in_b if i.metadata["projected"]]
        # CYS–GLU is projected onto b's residues; ALA–ASP falls on b's gap.
        assert [(i.endpoint1.name, i.endpoint1.number, i.endpoint2.name, i.endpoint2.number)
                for i in projected] == [('CYS', 202, 'GLU', 203)]
        assert projected[0].metadata["structures"] == ["a"]
        assert len(in_b) == 3

    def test_find_missing_interactions(self, aligned_kin):
        missing = aligned_kin.find_missing_interactions("b", min_conservation=0.5)
        assert _numbers(missing) == {(202, 203)}
        assert aligned_kin.find_missing_interactions("a", min_conservation=0.5) == []

    def test_similarity_uses_columns(self, aligned_kin):
        assert aligned_kin.calculate_network_similarity("a", "b") == 0.5

    def test_tables_and_summary(self, aligned_kin):
        frame = aligned_kin.to_dataframe()
        assert len(frame) == 2
        assert set(zip(frame["msa_pos1"], frame["msa_pos2"])) == {(1, 4), (2, 5)}
        assert {p['res1'] for p in aligned_kin.project_to_structure("b")} == {201, 202}
        assert "Shared contacts found: 2" in aligned_kin.summary()
        assert aligned_kin.analyze()["aligned"] is True

    def test_adding_an_unaligned_structure_drops_the_alignment(self, aligned_kin):
        with pytest.warns(UserWarning, match="not in the alignment"):
            aligned_kin.add_structure("c", [_residue_contact('ALA', 1, 'GLU', 4)])
        assert not aligned_kin.is_aligned

    def test_alignment_required_for_msa_methods(self):
        kin = KINNetwork()
        kin.add_structure("a", [_residue_contact('ALA', 1, 'GLU', 4)])
        assert list(kin.to_dataframe()["res1_num"]) == [1]
        with pytest.raises(ValueError, match="align"):
            kin.subtract("a", "a")
        with pytest.raises(ValueError, match="align"):
            kin.shared_contacts()

    def test_unknown_structure_is_rejected(self, aligned_kin):
        with pytest.raises(ValueError, match="Unknown structure"):
            aligned_kin.find_conserved_interactions(structure="z")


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


class TestInteractionNetwork:
    """Test InteractionNetwork class (base extended network)."""
    
    def test_create_network(self):
        """Test creating a InteractionNetwork."""
        network = InteractionNetwork(name="TestKINSHIP")
        assert network.name == "TestKINSHIP"
    
    def test_add_interaction(self):
        """Test adding interactions to InteractionNetwork."""
        network = InteractionNetwork()
        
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
        network = InteractionNetwork()
        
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
        network = InteractionNetwork()
        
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
        network = InteractionNetwork()
        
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
