import numpy as np
import pandas as pd

from kinship.analysis.conservation import IdentityConservation, StructuralConservation
from kinship.contacts import ContactResult, InteractionType
from kinship.contacts.detectors.base_pair import BasePairDetector
from kinship.core import MoleculeKind, Endpoint, Interaction
from kinship.kif import KIFNetwork
from kinship.kin import KINNetwork
from kinship.visualization import export_interactions_to_pymol, write_dual_pymol
from kinship.preparation import InputCollection, InputSource, PreparationPipeline


def interaction(number1=1, number2=2, chain1="A", chain2="A"):
    return Interaction(
        endpoint1=Endpoint(MoleculeKind.PROTEIN, "ALA", number1, chain1, "sidechain"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "GLY", number2, chain2, "mainchain"),
        interaction_type=InteractionType.HBOND,
        distance=2.9,
    )


def test_interaction_identity_includes_chain_and_entity_kind():
    protein = interaction(chain2="A")
    other_chain = interaction(chain2="B")
    water = Interaction(
        endpoint1=protein.endpoint1,
        endpoint2=Endpoint(MoleculeKind.WATER, "HOH", 2, "A"),
        interaction_type=InteractionType.HBOND,
    )
    assert len({protein, other_chain, water}) == 3


def test_contact_result_exposes_canonical_observation_channel():
    interactions = [interaction(), interaction(3, 4)]
    result = ContactResult(
        interactions=interactions,
        scores=pd.DataFrame([[0.0, 1.0], [1.0, 1.0]], columns=["old-a", "old-b"]),
        scoring_type="binary",
    )
    assert list(result.canonical_scores.columns) == [
        value.key.to_token() for value in interactions
    ]
    result.add_score_channel("custom", pd.DataFrame([[0.2, 0.8]]))
    assert list(result.get_score_channel("custom").columns) == list(
        result.canonical_scores.columns
    )


def test_network_facades_retain_contact_results_and_delegate_analysis():
    first = ContactResult(interactions=[interaction()])
    second = ContactResult(interactions=[interaction()])
    kin = KINNetwork("family")
    kin.add_result("first", first)
    kin.add_result("second", second)
    conservation = kin.analyze_conservation("identity")
    assert conservation.records[0].score == 1.0
    assert kin.results["first"] is first

    trajectory = ContactResult(
        interactions=[interaction()],
        scores=pd.DataFrame([[0.0], [0.5], [1.0]], columns=["legacy"]),
        scoring_type="sigmoid",
    )
    kif = KIFNetwork("trajectory")
    kif.add_result("trajectory", trajectory)
    kif.target_values = np.array([0.0, 1.0, 2.0])
    kif.target_type = "continuous"
    scores = kif.calculate_importance_scores("correlation")
    assert interaction().key.to_token() in scores


def test_structural_conservation_maps_numbering():
    reference = ContactResult(interactions=[interaction(10, 20)])
    target = ContactResult(interactions=[interaction(110, 120)])
    strategy = StructuralConservation(
        mappings={"target": {110: 10, 120: 20}},
        reference="reference",
    )
    result = strategy.analyze({"reference": reference, "target": target})
    assert result.records[0].score == 1.0


def test_shared_pymol_projection_is_entity_aware(tmp_path):
    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.NUCLEIC_ACID, "DA", 5, "N"),
        endpoint2=Endpoint(MoleculeKind.WATER, "HOH", 501, "W"),
        interaction_type=InteractionType.HBOND,
    )
    output = tmp_path / "network.pml"
    export_interactions_to_pymol([interaction_value], output)
    script = output.read_text()
    assert "name C4'" in script
    assert "resi 501 and chain W and resn HOH and name O*" in script


def test_pymol_ligand_selection_ignores_chain_and_places_sites(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(1.0, 2.0, 3.5),
            attributes={"site_id": 1001},
        ),
        interaction_type=InteractionType.VDW,
    )
    output = tmp_path / "ligand.pml"
    export_interactions_to_pymol([interaction_value], output)
    script = output.read_text()
    assert "pseudoatom lig_ATP_59, resi 59 and resn ATP and not name H*" in script
    assert "chain A" not in script
    assert "name CA" not in script
    assert "pseudoatom wcl_1001, pos=[1.000,2.000,3.500]" in script
    assert "distance interaction1, lig_ATP_59, wcl_1001" in script


def test_pymol_protein_ligand_dash_does_not_use_ligand_ca(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "THR", 37, "X"),
        interaction_type=InteractionType.HBOND,
    )
    interactions_path, residues_path = write_dual_pymol(
        tmp_path / "ligand.pml",
        interactions=[interaction_value],
    )
    dashes = interactions_path.read_text()
    assert "pseudoatom lig_ATP_59, resi 59 and resn ATP and not name H*" in dashes
    assert (
        "distance interaction1, lig_ATP_59, "
        "resi 37 and chain X and resn THR and name CA"
    ) in dashes
    assert dashes.count("distance interaction1") == 1
    spheres = residues_path.read_text()
    assert "show spheres, lig_ATP_59" in spheres
    assert "resi 59 and name CA" not in spheres


def test_visualize_writes_interaction_and_residue_pymol_files(tmp_path):
    from kinship.core.interaction_network import InteractionNetwork

    network = InteractionNetwork("demo")
    network.add_interaction(interaction())
    interactions_path, residues_path = write_dual_pymol(
        tmp_path / "network.pml",
        interactions=network.interactions,
    )
    assert interactions_path.name == "network_interactions.pml"
    assert residues_path.name == "network_residues.pml"
    assert "distance interaction" in interactions_path.read_text()
    spheres = residues_path.read_text()
    assert "show spheres, resi" in spheres
    assert "set sphere_scale" in spheres
    assert "name CA" in spheres
    assert "All_Spheres" in spheres
    assert "set sphere_color, red" in spheres

    network.visualize(str(tmp_path / "from_network.pml"))
    assert (tmp_path / "from_network_interactions.pml").exists()
    assert (tmp_path / "from_network_residues.pml").exists()
    assert not (tmp_path / "from_network.pml").exists()


def _atom(serial, name, residue, chain, resid, xyz):
    x, y, z = xyz
    element = name[0]
    return (
        f"ATOM  {serial:5d} {name:^4s} {residue:>3s} {chain}{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}\n"
    )


def test_preparation_and_detailed_base_pair_detection(tmp_path):
    pdb = tmp_path / "dna.pdb"
    pdb.write_text(
        _atom(1, "N6", "DA", "A", 1, (0, 0, 0))
        + _atom(2, "N1", "DA", "A", 1, (0, 1, 0))
        + _atom(3, "N3", "DT", "B", 2, (0, 0, 3))
        + _atom(4, "O4", "DT", "B", 2, (0, 1, 3))
        + "END\n"
    )
    inputs = InputCollection.from_sources([InputSource("dna", str(pdb))])
    prepared = PreparationPipeline().prepare(inputs)
    assert {endpoint.kind for endpoint in prepared.sources["dna"].endpoints} == {
        MoleculeKind.NUCLEIC_ACID
    }
    detected = BasePairDetector().detect(
        1, 2, prepared.sources["dna"].universe
    )
    assert detected and detected[0].interaction_type == InteractionType.BASE_PAIR


def test_named_channels_round_trip_json(tmp_path):
    value = interaction()
    result = ContactResult(
        interactions=[value],
        scores=pd.DataFrame([[1.0]], columns=["legacy"]),
    )
    result.add_score_channel("importance", pd.DataFrame([[0.75]]))
    path = tmp_path / "result.json"
    result.save(path)
    loaded = ContactResult.load(path)
    assert loaded.get_score_channel("importance").iloc[0, 0] == 0.75
    assert loaded.interactions[0].endpoint1 == value.endpoint1
