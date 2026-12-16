"""Set operations across ContactResult and the network facades."""

import pytest

from kinship import (
    ContactResult,
    Endpoint,
    Interaction,
    InteractionType,
    KIFNetwork,
    KINNetwork,
    WatConNetwork,
)
from kinship.visualization import subtract_networks, symmetric_difference


def _contact(
    name1, number1, name2, number2,
    kind=InteractionType.HBOND,
    chain1="A", chain2="A",
    distance=0.0,
    part1="sc", part2="sc",
):
    return Interaction(
        Endpoint.from_residue(name1, number1, chain=chain1, part=part1),
        Endpoint.from_residue(name2, number2, chain=chain2, part=part2),
        kind,
        distance=distance,
    )


def _numbers(result):
    return {tuple(sorted((item["res1"], item["res2"]))) for item in result.contacts}


def _aligned_kin(sequences, contacts, residue_maps=None):
    """KINNetwork aligned with a given MSA, one structure per sequence."""
    from kinship.alignment.msa import MultipleSequenceAlignment

    kin = KINNetwork("aligned")
    for name, interactions in contacts.items():
        kin.add_structure(name, interactions)
    return kin.align(
        msa=MultipleSequenceAlignment(sequences=sequences),
        residue_maps=residue_maps or {},
    )


def test_subtract_kin_from_kif_and_watcon():
    shared = _contact("ALA", 10, "GLY", 20)
    kin_only = _contact("ALA", 10, "SER", 30)
    water = _contact("HOH", 10, "ALA", 20, chain1="W")

    kin = KINNetwork("kin")
    kin.add_interactions([shared, kin_only])
    kif = KIFNetwork("kif")
    kif.add_interaction(Interaction(
        Endpoint.from_residue("GLY", 20, chain="A"),
        Endpoint.from_residue("ALA", 10, chain="A"),
        InteractionType.HBOND,
    ))
    watcon = WatConNetwork("watcon")
    watcon.add_interaction(water)

    only_kin = subtract_networks(kin, kif, name_a="KIN", name_b="KIF")
    assert _numbers(only_kin) == {(10, 30)}
    assert only_kin.contacts[0]["source"] == "KIN"

    water_vs_protein = subtract_networks(watcon, kin, name_a="WatCon", name_b="KIN")
    assert water_vs_protein.n_contacts == 1
    assert {water_vs_protein.contacts[0]["res1_name"], water_vs_protein.contacts[0]["res2_name"]} == {"HOH", "ALA"}


def test_subtract_contact_result_and_several_networks():
    shared = _contact("ALA", 10, "GLY", 20)
    extra = _contact("VAL", 5, "LEU", 8)
    result = ContactResult(interactions=[shared, extra])
    kin = KINNetwork("kin")
    kin.add_interaction(shared)
    kif = KIFNetwork("kif")
    kif.add_interaction(_contact("VAL", 5, "LEU", 8, kind=InteractionType.VDW))

    difference = subtract_networks(result, [kin, kif], name_a="result")
    assert _numbers(difference) == {(5, 8)}
    assert difference.operation.startswith("result - [2 networks]")

    named = subtract_networks(result, [kin, kif], name_a="result", name_b="KIN and KIF")
    assert named.operation == "result - KIN and KIF"
    assert named.source_networks == ["result", "KIN and KIF"]
    assert subtract_networks(result, kin).operation == "A - B"


def test_tuple_lists_still_match_on_residue_number():
    difference = subtract_networks(
        [(1, 2, "hbond"), (3, 4, "hbond")],
        [(2, 1, "hbond")],
    )
    assert _numbers(difference) == {(3, 4)}


def test_aligned_kin_subtract_matches_msa_columns():
    # b has a gap where a has its second residue, so b's residue 2 aligns with a's residue 3.
    sequences = {"a": "ACD", "b": "A-D"}
    shared_columns = _contact("ALA", 1, "ASP", 3)
    only_in_a = _contact("ALA", 1, "CYS", 2)
    same_columns_other_type = _contact("ALA", 1, "ASP", 3, kind=InteractionType.VDW)
    kin = _aligned_kin(
        sequences,
        {
            "a": [shared_columns, only_in_a, same_columns_other_type],
            "b": [_contact("ALA", 1, "ASP", 2)],
        },
    )

    difference = kin.subtract("a", "b")
    columns = {(item["msa_pos1"], item["msa_pos2"], item["type"]) for item in difference.contacts}
    assert columns == {(1, 2, "hbond"), (1, 3, "vdw")}
    kept = next(item for item in difference.contacts if item["type"] == "hbond")
    assert (kept["res1"], kept["res2"]) == (1, 2)
    assert kept["structure"] == "a"


def test_subtract_matches_contacts_when_pdb_numbering_is_shifted():
    sequence = ("A" * 143) + "I" + ("A" * 11) + "Q" + ("A" * 4)
    sequences = {"amber": sequence, "pdb": sequence}
    kin = _aligned_kin(
        sequences,
        {
            "amber": [_contact("ILE", 144, "GLN", 156)],
            "pdb": [_contact("ILE", 145, "GLN", 157)],
        },
        residue_maps={
            "amber": {144: ("ILE", 144), 156: ("GLN", 156)},
            "pdb": {144: ("ILE", 145), 156: ("GLN", 157)},
        },
    )

    difference = kin.subtract("amber", "pdb")
    assert difference.contacts == []


def _packing_result(distance_a, kind_b, distance_b, part1="sc", part2="sc"):
    return _aligned_kin(
        {"a": "VM", "b": "VM"},
        {
            "a": [
                _contact("VAL", 1, "MET", 2, kind=InteractionType.HYDROPHOBIC, distance=distance_a),
            ],
            "b": [
                _contact(
                    "VAL", 1, "MET", 2,
                    kind=kind_b, distance=distance_b, part1=part1, part2=part2,
                ),
            ],
        },
    )


def test_subtraction_maps_aligned_hbonds_and_packing_only():
    """Shifted residue numbers match only when the alignment columns match.

    Same PDB numbers on different columns stay in the difference. A hydrophobic
    contact matches side-chain van der Waals on those columns, and stays when
    the other structure has a backbone van der Waals contact or a hydrogen bond.
    """
    sequence = "IVLMQ"
    sequences = {"amber": sequence, "pdb": sequence}
    kin = _aligned_kin(
        sequences,
        {
            "amber": [
                _contact("ILE", 1, "GLN", 5),
                _contact("VAL", 2, "LEU", 3),
                _contact("VAL", 2, "MET", 4, kind=InteractionType.HYDROPHOBIC, distance=3.97),
                _contact("LEU", 3, "GLN", 5, kind=InteractionType.HYDROPHOBIC, distance=3.8),
                _contact("ILE", 1, "LEU", 3, kind=InteractionType.HYDROPHOBIC, distance=3.5),
                _contact("MET", 4, "GLN", 5, kind=InteractionType.HYDROPHOBIC, distance=3.6),
            ],
            "pdb": [
                _contact("ILE", 2, "GLN", 6),
                _contact("ILE", 2, "VAL", 3),
                _contact(
                    "VAL", 3, "MET", 5,
                    kind=InteractionType.VDW, distance=3.32, part1="wc", part2="wc",
                ),
                _contact(
                    "LEU", 4, "GLN", 6,
                    kind=InteractionType.VDW, distance=3.3, part1="mc", part2="mc",
                ),
                _contact("ILE", 2, "LEU", 4),
                _contact(
                    "MET", 5, "GLN", 6,
                    kind=InteractionType.VDW, distance=3.4, part1="sc", part2="mc",
                ),
            ],
        },
        residue_maps={
            "amber": {
                1: ("ILE", 1), 2: ("VAL", 2), 3: ("LEU", 3), 4: ("MET", 4), 5: ("GLN", 5),
            },
            "pdb": {
                1: ("ILE", 2), 2: ("VAL", 3), 3: ("LEU", 4), 4: ("MET", 5), 5: ("GLN", 6),
            },
        },
    )

    difference = kin.subtract("amber", "pdb")
    kept = {(item["msa_pos1"], item["msa_pos2"], item["type"]) for item in difference.contacts}
    assert kept == {
        (2, 3, "hbond"),
        (1, 3, "hydrophobic"),
        (3, 5, "hydrophobic"),
        (4, 5, "hydrophobic"),
    }


def test_sidechain_packing_matches_across_the_hydrophobic_cutoff():
    # Side-chain carbons on either side of 4.0 Å, including the case where the
    # van der Waals record stores a closer backbone distance.
    for hydrophobic, vdw in ((3.935, 4.009), (3.885, 4.140), (3.974, 3.323), (3.2, 4.4)):
        close = _packing_result(hydrophobic, InteractionType.VDW, vdw).subtract("a", "b")
        assert close.contacts == []

    backbone = _packing_result(
        3.974, InteractionType.VDW, 3.323, part1="mc", part2="mc"
    ).subtract("a", "b")
    assert [item["type"] for item in backbone.contacts] == ["hydrophobic"]


def test_subtracted_contacts_export_pymol_anchors(tmp_path):
    kin = KINNetwork("kin")
    kin.add_interaction(_contact("ALA", 10, "GLY", 20))
    watcon = WatConNetwork("watcon")
    watcon.add_interaction(_contact("HOH", 5, "ALA", 10, chain1="W"))

    protein = subtract_networks(kin, watcon)
    protein_script = tmp_path / "protein.pml"
    protein.visualize(protein_script)
    protein_text = protein_script.read_text()
    assert "resi 10 and chain A and resn ALA and name CA" in protein_text
    assert "resi 20 and chain A and resn GLY and name CA" in protein_text

    water = subtract_networks(watcon, kin)
    water_path = tmp_path / "water.pml"
    water.visualize(water_path)
    water_text = water_path.read_text()
    assert "resi 5 and chain W and resn HOH and name O*" in water_text


def test_msa_subtraction_exports_source_residue_numbers(tmp_path):
    sequences = {"a": "ACD", "b": "A-D"}
    kin = _aligned_kin(
        sequences,
        {
            "a": [_contact("ALA", 1, "CYS", 2)],
            "b": [],
        },
    )
    script = tmp_path / "diff.pml"
    kin.subtract("a", "b").visualize(script)
    text = script.read_text()
    assert "resi 1 and chain A and resn ALA and name CA" in text
    assert "resi 2 and chain A and resn CYS and name CA" in text


def _water_contact(partner_number, water_name, water_number, coordinate, partner="ALA"):
    return Interaction(
        Endpoint.from_residue(partner, partner_number, chain="A"),
        Endpoint.from_residue(water_name, water_number, chain="W", coordinate=coordinate),
        InteractionType.HBOND,
    )


def test_water_cluster_matches_an_individual_water_by_coordinate():
    individual = ContactResult(interactions=[
        _water_contact(10, "HOH", 5, (0.0, 0.0, 0.0)),
        _water_contact(20, "HOH", 6, (8.0, 0.0, 0.0)),
        _contact("ALA", 10, "GLY", 20),
    ])
    clustered = ContactResult(interactions=[
        _water_contact(10, "WCL", 1, (0.4, 0.0, 0.0)),
    ])

    difference = subtract_networks(individual, clustered, site_cutoff=1.5)
    numbers = _numbers(difference)
    assert (10, 5) not in numbers and (5, 10) not in numbers
    assert (6, 20) in numbers or (20, 6) in numbers
    assert (10, 20) in numbers or (20, 10) in numbers


def test_msa_subtraction_matches_waters_spatially():
    sequences = {"a": "ACD", "b": "A-D"}
    kin = _aligned_kin(
        sequences,
        {
            "a": [
                _water_contact(3, "HOH", 9, (0.0, 0.0, 0.0)),
                _water_contact(2, "HOH", 8, (6.0, 0.0, 0.0)),
            ],
            "b": [
                _water_contact(2, "WCL", 1, (0.2, 0.0, 0.0)),
            ],
        },
    )
    difference = kin.subtract("a", "b")
    columns = {item.get("msa_pos1") for item in difference.contacts}
    assert 3 not in columns
    assert 2 in columns


def test_symmetric_difference_labels_the_source_network():
    kin = KINNetwork("kin")
    kin.add_interaction(_contact("ALA", 10, "GLY", 20))
    watcon = WatConNetwork("watcon")
    watcon.add_interaction(_contact("HOH", 10, "ALA", 20, chain1="W"))

    difference = symmetric_difference(kin, watcon, name_a="KIN", name_b="WatCon")
    sources = {item["source"] for item in difference.contacts}
    assert difference.n_contacts == 2
    assert sources == {"KIN", "WatCon"}


def _two_alanine_pdb(path, gap):
    """ALA 1 and ALA 2 with identical geometry, ALA 2 shifted ``gap`` Å along z."""
    atoms = [("N", 0.0, 0.0, 0.0), ("CA", 1.45, 0.0, 0.0), ("C", 2.0, 1.2, 0.0),
             ("O", 1.6, 2.3, 0.0), ("CB", 1.95, -0.8, 1.2)]
    lines = []
    for resid, dz in ((1, 0.0), (2, gap)):
        for name, x, y, z in atoms:
            lines.append(
                f"ATOM  {len(lines) + 1:5d}  {name:<3} ALA A{resid:4d}    "
                f"{x:8.3f}{y:8.3f}{z + dz:8.3f}  1.00  0.00           {name[0]}"
            )
    path.write_text("\n".join(lines) + "\nEND\n")
    return str(path)


def test_subtract_reports_partner_distance_and_applies_tolerance(tmp_path):
    from kinship.alignment.msa import MultipleSequenceAlignment

    kin = KINNetwork("aligned")
    kin.add_structure(
        "a",
        [_contact("ALA", 1, "ALA", 2, kind=InteractionType.VDW, distance=4.4),
         _contact("ALA", 1, "ALA", 2, kind=InteractionType.HBOND, distance=2.9)],
        topology=_two_alanine_pdb(tmp_path / "a.pdb", 4.4),
    )
    # CB–CB is 4.6 Å in b: past the 4.5 Å van der Waals cutoff.
    kin.add_structure("b", [], topology=_two_alanine_pdb(tmp_path / "b.pdb", 4.6))
    kin.align(
        msa=MultipleSequenceAlignment(sequences={"a": "AA", "b": "AA"}),
        residue_maps={name: {1: ("ALA", 1), 2: ("ALA", 2)} for name in ("a", "b")},
    )

    strict = kin.subtract("a", "b")
    vdw = next(item for item in strict.contacts if item["type"] == "vdw")
    assert vdw["b_distance"] == pytest.approx(4.6, abs=1e-3)
    assert vdw["b_structure"] == "b"
    assert {item["type"] for item in kin.subtract("a", "b", tolerance=0.05).contacts} == {"vdw", "hbond"}
    # Within 4.5 + 0.2 Å the van der Waals contact is dropped; the H-bond never is.
    assert {item["type"] for item in kin.subtract("a", "b", tolerance=0.2).contacts} == {"hbond"}


def test_subtract_partner_distance_is_none_without_coordinates():
    kin = _aligned_kin(
        {"a": "ACD", "b": "A-D"},
        {"a": [_contact("ALA", 1, "ASP", 3, kind=InteractionType.VDW)], "b": []},
    )
    contact = kin.subtract("a", "b", tolerance=10.0).contacts[0]
    assert contact["b_distance"] is None and contact["b_structure"] is None


def test_aligned_kin_draws_through_visualize(tmp_path):
    sequences = {"a": "ACD", "b": "ACD"}
    contact = _contact("ALA", 1, "CYS", 2)
    kin = _aligned_kin(sequences, {"a": [contact], "b": [contact]})

    with pytest.raises(ValueError, match="structure="):
        kin.visualize(str(tmp_path / "missing.pml"))

    interactions_path, residues_path = kin.visualize(
        str(tmp_path / "conserved.pml"), structure="a", min_conservation=1.0
    )
    assert interactions_path == tmp_path / "visualization" / "conserved_kin_conservation_interactions.pml"
    assert (
        "resi 1 and chain A and resn ALA and name CA, resi 2 and chain A and resn CYS and name CA"
        in interactions_path.read_text()
    )
    assert "show spheres, resi 1 and chain A and resn ALA and name CA" in residues_path.read_text()

    # visualize is the one PyMOL entry point, including on subtraction results.
    assert not hasattr(kin, "to_pymol")
    assert not hasattr(kin.subtract("a", "b"), "to_pymol")


def test_subtraction_keeps_water_site_positions_for_pymol(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    site = Endpoint(MoleculeKind.WATER_SITE, "WCL", 9001, coordinate=(1.0, 2.0, 3.0))
    with_site = [Interaction(Endpoint.from_residue("ALA", 10, chain="A"), site, InteractionType.HBOND)]
    script = tmp_path / "difference.pml"
    subtract_networks(with_site, [_contact("ALA", 10, "GLY", 20)]).visualize(script)
    text = script.read_text()
    assert "pseudoatom wcl_9001, pos=[1.000,2.000,3.000]" in text
    assert "resi 10 and chain A and resn ALA and name CA, wcl_9001" in text
