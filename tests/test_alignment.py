"""Pairwise sequence alignment, including a short protein against a longer homolog."""

import numpy as np
import pytest

from kinship.alignment.msa import pairwise_msa
from kinship.alignment.msa import pairwise_index_pairs

# E. coli MarA (UniProt P0ACH5) and Rob (P0ACI0). Rob's N-terminal domain is
# the MarA homolog; its ~170-residue C-terminal domain has no MarA counterpart.
MARA = (
    "MSRRNTDAITIHSILDWIEDNLESPLSLEKVSERSGYSKWHLQRMFKKETGHSLGQYIRSRKMTEIAQKLKE"
    "SNEPILYLAERYGFESQQTLTRTFKNYFDVPPHKYRMTNMQGESRFLHPLNHYNS"
)
ROB = (
    "MDQAGIIRDLLIWLEGHLDQPLSLDNVAAKAGYSKWHLQRMFKDVTGHAIGAYIRARRLSKSAVALRLTARPI"
    "LDIALQYRFDSQQTFTRAFKKQFAQTPALYRRSPEWSAFGIRPPLRLGEFTMPEHKFVTLEDTPLIGVTQSYSC"
    "SLEQISDFRHEMRYQFWHDFLGNAPTIPPVLYGLNETRPSQDKDDEQEVFYTTALAQDQADGYVLTGHPVMLQG"
    "GEYVMFTYEGLGTGVQEFILTVYGTCMPMLNLTRRKGQDIERYYPAEDAKAGDRPINLRCELLIPIRR"
)
# 0-based. Rob lacks MarA's first four residues, so through both
# helix-turn-helix motifs MarA index i pairs with Rob index i - 4.
MARA_CONSERVED = range(4, 100)
ROB_OFFSET = 4
# Rob's N-terminal (MarA-like) domain ends well before this index.
ROB_DOMAIN_END = 140


def _msa_pairs(first, second):
    msa = pairwise_msa({"first": first, "second": second})
    rows = msa.get_sequence("first"), msa.get_sequence("second")
    assert rows[0].replace("-", "") == first
    assert rows[1].replace("-", "") == second
    pairs, i, j = [], 0, 0
    for a, b in zip(*rows):
        if a != "-" and b != "-":
            pairs.append((i, j))
        i += a != "-"
        j += b != "-"
    return pairs


def _structural_pairs(first, second):
    return pairwise_index_pairs(first, second)


ALIGNERS = pytest.mark.parametrize(
    "pairs_of", [_msa_pairs, _structural_pairs], ids=["pairwise_msa", "structural"]
)


@ALIGNERS
@pytest.mark.parametrize("mara_first", [True, False], ids=["MarA-Rob", "Rob-MarA"])
def test_short_homolog_pairs_only_with_the_matching_domain(pairs_of, mara_first):
    if mara_first:
        mara_to_rob = dict(pairs_of(MARA, ROB))
    else:
        mara_to_rob = {mara: rob for rob, mara in pairs_of(ROB, MARA)}

    # Rob's extra C-terminal domain is an overhang: nothing in MarA pairs with it.
    assert max(mara_to_rob.values()) < ROB_DOMAIN_END
    assert all(mara_to_rob.get(i) == i - ROB_OFFSET for i in MARA_CONSERVED)


@ALIGNERS
def test_mara_tail_after_residue_118_does_not_reach_rob_c_terminal_domain(pairs_of):
    mara_to_rob = dict(pairs_of(MARA[:118], ROB))
    assert max(mara_to_rob.values()) < ROB_DOMAIN_END
    assert all(mara_to_rob.get(i) == i - ROB_OFFSET for i in MARA_CONSERVED)


@ALIGNERS
def test_internal_deletion_is_one_gap(pairs_of):
    short = MARA[:40] + MARA[60:]
    expected = [(i, i) for i in range(40)] + [(i, i + 20) for i in range(40, len(short))]
    assert pairs_of(short, MARA) == expected


@ALIGNERS
def test_identical_sequences_align_one_to_one(pairs_of):
    assert pairs_of(ROB, ROB) == [(i, i) for i in range(len(ROB))]


@ALIGNERS
def test_letters_outside_blosum62_align_as_unknown(pairs_of):
    # J is not in BLOSUM62; it aligns like X and the rest still pairs one-to-one.
    with_unknown = MARA[:50] + "J" + MARA[50:]
    pairs = pairs_of(with_unknown, MARA)
    assert all((i, i) in pairs for i in range(50))
    assert all((i + 1, i) in pairs for i in range(50, len(MARA)))


def _ca_pdb(path, sequence):
    """One CA per residue, numbered from 1, chain A."""
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    lines = [
        f"ATOM  {i:5d}  CA  {ONE_TO_THREE[letter]} A{i:4d}    "
        f"{3.8 * i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        for i, letter in enumerate(sequence, start=1)
    ]
    path.write_text("\n".join(lines) + "\nEND\n")
    return str(path)


def _kin(tmp_path):
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    kin.add_structure("mara", [], topology=_ca_pdb(tmp_path / "mara.pdb", MARA))
    kin.add_structure("rob", [], topology=_ca_pdb(tmp_path / "rob.pdb", ROB))
    return kin


def test_kin_aligns_mara_and_rob_by_their_shared_domain(tmp_path):
    kin = _kin(tmp_path).align()
    assert kin.metadata["alignment_method"] == "pairwise"
    mapper = kin.alignment
    rob_of = {
        number: mapper.residue_at("rob", mapper.column("mara", number))
        for number in range(1, len(MARA) + 1)
    }
    # Residue numbers are 1-based here.
    assert all(rob_of[i + 1] == i + 1 - ROB_OFFSET for i in MARA_CONSERVED)
    assert max(rob for rob in rob_of.values() if rob is not None) < ROB_DOMAIN_END


def test_kin_uses_muscle_for_two_structures_when_asked(tmp_path):
    from kinship.alignment.msa import find_muscle

    if not find_muscle():
        pytest.skip("MUSCLE is not installed")
    kin = _kin(tmp_path).align(aligner="muscle")
    assert kin.metadata["alignment_method"] == "muscle"


# --- Superposition: residue pairing by number versus by sequence -------------


def _ca_coords_pdb(path, sequence, first_number, coords):
    """One CA per residue, numbered from ``first_number``, at ``coords``."""
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    lines = [
        f"ATOM  {k + 1:5d}  CA  {ONE_TO_THREE[letter]} A{first_number + k:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        for k, (letter, (x, y, z)) in enumerate(zip(sequence, coords))
    ]
    path.write_text("\n".join(lines) + "\nEND\n")
    return str(path)


def _random_walk(n, seed):
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n, 3))
    steps *= 3.8 / np.linalg.norm(steps, axis=1, keepdims=True)
    return np.cumsum(steps, axis=0)


def _rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


# The MarA core (MarA residues 5-100) and Rob residues 1-96 correspond one to
# one. Both files share residue numbers 5-100, which name different residues.
CORE = MARA[4:100]
CORE_FIRST_NUMBER = 5
ROB_LENGTH = 250


def _offset_homolog_pdbs(tmp_path):
    """Reference MarA core and a moved Rob whose first 96 CAs sit on it."""
    core_xyz = _random_walk(len(CORE), seed=1)
    rotation, shift = _rotation(seed=2), np.array([30.0, -12.0, 7.0])
    rob_xyz = np.vstack([
        core_xyz @ rotation + shift,
        500.0 + _random_walk(ROB_LENGTH - len(CORE), seed=3),
    ])
    reference = _ca_coords_pdb(tmp_path / "mara_core.pdb", CORE, CORE_FIRST_NUMBER, core_xyz)
    mobile = _ca_coords_pdb(tmp_path / "rob.pdb", ROB[:ROB_LENGTH], 1, rob_xyz)
    return reference, mobile, core_xyz, rob_xyz


def test_superposition_aligns_homologs_whose_numbers_overlap(tmp_path):
    from kinship.alignment.superposition import superpose

    reference, mobile, core_xyz, rob_xyz = _offset_homolog_pdbs(tmp_path)
    placed = superpose(reference, mobile)
    np.testing.assert_allclose(placed.apply(rob_xyz[: len(CORE)]), core_xyz, atol=1e-3)


def test_superposition_pairs_homologs_by_sequence(tmp_path):
    from kinship.alignment.superposition import superpose

    reference, mobile, _, _ = _offset_homolog_pdbs(tmp_path)
    pairs = sorted((number, partner[1]) for (_, number), partner in superpose(reference, mobile).residues.items())
    assert pairs == [(1 + k, CORE_FIRST_NUMBER + k) for k in range(len(CORE))]


def _same_protein_pdbs(tmp_path):
    """Rob 1-96 twice, moved; the copy has a point mutation and lacks residue 40."""
    xyz = _random_walk(96, seed=4)
    rotation, shift = _rotation(seed=5), np.array([-8.0, 4.0, 15.0])
    mutant = ROB[:20] + ("A" if ROB[20] != "A" else "G") + ROB[21:96]
    keep = [k for k in range(96) if k != 39]
    reference = _ca_coords_pdb(tmp_path / "rob.pdb", ROB[:96], 1, xyz)
    mobile_path = tmp_path / "rob_mutant.pdb"
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    moved = xyz @ rotation + shift
    mobile_path.write_text("\n".join(
        f"ATOM  {n + 1:5d}  CA  {ONE_TO_THREE[mutant[k]]} A{k + 1:4d}    "
        f"{moved[k][0]:8.3f}{moved[k][1]:8.3f}{moved[k][2]:8.3f}  1.00  0.00           C"
        for n, k in enumerate(keep)
    ) + "\nEND\n")
    return reference, str(mobile_path), xyz, moved, keep


def test_superposition_pairs_the_same_protein_by_number(tmp_path):
    from kinship.alignment.superposition import superpose

    reference, mobile, xyz, moved, keep = _same_protein_pdbs(tmp_path)
    placed = superpose(reference, mobile)
    np.testing.assert_allclose(placed.apply(moved), xyz, atol=1e-3)
    assert sorted(number for _, number in placed.residues) == [k + 1 for k in keep]
    assert all(partner[1] == number for (_, number), partner in placed.residues.items())


def test_pairwise_msa_keeps_original_letters():
    msa = pairwise_msa({"a": MARA[:50] + "J" + MARA[50:], "b": MARA})
    assert "J" in msa.get_sequence("a")
    assert msa.method == "pairwise"


# --- Chains: a residue is identified by its chain and number ------------------

DIMER_SEQ = ROB[:60]


def _chains_pdb(path, chains, chain_ids=True):
    """CA-only PDB. ``chains`` is [(chain, sequence, first_number, coords or None)]."""
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    lines = []
    for chain, sequence, first, coords in chains:
        if coords is None:
            start = len(lines)
            coords = [(3.8 * (start + k + 1), 0.0, 0.0) for k in range(len(sequence))]
        for k, (letter, (x, y, z)) in enumerate(zip(sequence, coords)):
            label = chain if chain_ids else " "
            lines.append(
                f"ATOM  {len(lines) + 1:5d}  CA  {ONE_TO_THREE[letter]} {label}{first + k:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
            )
    path.write_text("\n".join(lines) + "\nEND\n")
    return str(path)


def _contact(chain1, number1, chain2, number2):
    from kinship import Endpoint, Interaction, InteractionType
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    return Interaction(
        Endpoint.from_residue(ONE_TO_THREE[DIMER_SEQ[number1 - 1]], number1, chain=chain1),
        Endpoint.from_residue(ONE_TO_THREE[DIMER_SEQ[number2 - 1]], number2, chain=chain2),
        InteractionType.HBOND,
    )


def _dimer_kin(tmp_path, contacts, chain_ids=True):
    """Each structure: chains A and B, both Rob 1-60 numbered 1-60."""
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    for name, interactions in contacts.items():
        pdb = _chains_pdb(
            tmp_path / f"{name}.pdb",
            [("A", DIMER_SEQ, 1, None), ("B", DIMER_SEQ, 1, None)],
            chain_ids=chain_ids,
        )
        kin.add_structure(name, interactions, topology=pdb)
    return kin


def test_kin_does_not_match_a_contact_in_another_chain(tmp_path):
    kin = _dimer_kin(tmp_path, {
        "x": [_contact("B", 10, "B", 30)],
        "y": [_contact("A", 10, "A", 30)],
    }).align(chain="A")
    assert kin.shared_contacts(min_structures=2) == []
    assert kin.alignment.column("x", 10, chain="B") is None

    same_chain = _dimer_kin(tmp_path, {
        "x": [_contact("A", 10, "A", 30)],
        "y": [_contact("A", 10, "A", 30)],
    }).align(chain="A")
    assert len(same_chain.shared_contacts(min_structures=2)) == 1


def test_kin_aligns_two_chains_joined_by_selections(tmp_path):
    both = ["chainID A", "chainID B"]
    kin = _dimer_kin(tmp_path, {
        "x": [_contact("A", 10, "B", 30)],
        "y": [_contact("B", 10, "A", 30)],
    }).align(selections={"x": both, "y": both})
    assert kin.alignment.column("x", 10, chain="A") != kin.alignment.column("x", 10, chain="B")
    assert kin.shared_contacts(min_structures=2) == []

    same = _dimer_kin(tmp_path, {
        "x": [_contact("A", 10, "B", 30)],
        "y": [_contact("A", 10, "B", 30)],
    }).align(selections={"x": both, "y": both})
    assert len(same.shared_contacts(min_structures=2)) == 1


def test_project_keeps_the_chain_of_the_target_residue(tmp_path):
    both = ["chainID A", "chainID B"]
    kin = _dimer_kin(tmp_path, {
        "x": [_contact("A", 10, "B", 30)],
        "y": [_contact("A", 5, "A", 20), _contact("A", 6, "A", 21)],
    }).align(selections={"x": both, "y": both})
    projected = kin._project(_contact("A", 10, "B", 30), "x", "y")
    assert (projected.endpoint1.chain, projected.endpoint1.number) == ("A", 10)
    assert (projected.endpoint2.chain, projected.endpoint2.number) == ("B", 30)


@pytest.mark.parametrize("contact_chain", ["A", ""], ids=["labelled-A", "unlabelled"])
def test_kin_aligns_a_chainless_topology(tmp_path, contact_chain):
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    for name in ("x", "y"):
        pdb = _chains_pdb(tmp_path / f"{name}.pdb", [("A", DIMER_SEQ, 1, None)], chain_ids=False)
        kin.add_structure(name, [_contact(contact_chain, 10, contact_chain, 30)], topology=pdb)
    kin.align()
    assert len(kin.shared_contacts(min_structures=2)) == 1


def test_kin_chainless_repeated_numbering_aligns_the_first_copy(tmp_path):
    # Contact analysis labels the first copy of each number A, the next B.
    kin = _dimer_kin(tmp_path, {
        "x": [_contact("B", 10, "B", 30)],
        "y": [_contact("A", 10, "A", 30)],
    }, chain_ids=False).align()
    assert kin.shared_contacts(min_structures=2) == []
    assert kin.alignment.column("x", 10, chain="A") is not None
    assert kin.alignment.column("x", 10, chain="B") is None


def test_residue_mapper_needs_a_chain_for_a_number_in_two_chains():
    from kinship.alignment.msa import MultipleSequenceAlignment
    from kinship.alignment.residue_mapping import ResidueMapper

    msa = MultipleSequenceAlignment(sequences={"x": "AKGAKG", "y": "AKGAKG"})
    names = ("ALA", "LYS", "GLY")
    two_chains = {
        k + 1: (names[k % 3], k % 3 + 1, "A" if k < 3 else "B") for k in range(6)
    }
    mapper = ResidueMapper(msa, pdb_residue_mappings={"x": two_chains, "y": two_chains})
    assert mapper.column("x", 1, chain="B") == 4
    assert mapper.map_residue("x", "y", 2, chain="B") == 2
    with pytest.raises(ValueError, match="chain"):
        mapper.column("x", 1)

    # Without chains, a repeated number cannot be told apart.
    no_chains = {k + 1: (names[k % 3], k % 3 + 1) for k in range(6)}
    with pytest.raises(ValueError, match="more than once"):
        ResidueMapper(msa, pdb_residue_mappings={"x": no_chains})

    # A map without chains matches the number in any chain.
    single = {k + 1: (names[k], k + 1) for k in range(3)}
    msa3 = MultipleSequenceAlignment(sequences={"x": "AKG", "y": "AKG"})
    mapper3 = ResidueMapper(msa3, pdb_residue_mappings={"x": single, "y": single})
    assert mapper3.column("x", 2, chain="Q") == 2


def test_msa_subtract_superposes_on_the_aligned_chain(tmp_path):
    from kinship.kin._msa_subtract import _aligned_frame_transform, _reference_structure

    chain_a, chain_b = _random_walk(60, seed=6), 40.0 + _random_walk(60, seed=7)
    rotation, shift = _rotation(seed=8), np.array([5.0, 25.0, -10.0])
    moved_b = chain_b @ rotation + shift
    elsewhere_a = chain_a + np.array([-60.0, 0.0, 30.0])

    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    kin.add_structure("x", [_contact("B", 10, "B", 30)], topology=_chains_pdb(
        tmp_path / "x.pdb", [("A", DIMER_SEQ, 1, chain_a), ("B", DIMER_SEQ, 1, chain_b)]))
    kin.add_structure("y", [_contact("B", 10, "B", 30)], topology=_chains_pdb(
        tmp_path / "y.pdb", [("A", DIMER_SEQ, 1, elsewhere_a), ("B", DIMER_SEQ, 1, moved_b)]))
    kin.align(chain="B")
    fit_rotation, fit_translation = _aligned_frame_transform(
        kin.results, kin.alignment, _reference_structure(kin.results, ["x", "y"]), "y"
    )
    np.testing.assert_allclose(moved_b @ fit_rotation + fit_translation, chain_b, atol=1e-3)


# --- Mappers built from structure files use PDB residue numbers ---------------


def test_mapper_from_topologies_uses_pdb_residue_numbers(tmp_path):
    from kinship.alignment.msa import align_sequences
    from kinship.alignment.residue_mapping import ResidueMapper
    from kinship.alignment.sequence_utils import sequence_from_topology

    paths = {
        "first": _chains_pdb(tmp_path / "a.pdb", [("A", DIMER_SEQ, 101, None)]),
        "second": _chains_pdb(tmp_path / "b.pdb", [("A", DIMER_SEQ, 1, None)]),
    }
    read = {source_id: sequence_from_topology(path, chain="A") for source_id, path in paths.items()}
    mapper = ResidueMapper(
        align_sequences({source_id: sequence.protein for source_id, sequence in read.items()}),
        reference="second",
        pdb_residue_mappings={source_id: sequence.residue_map for source_id, sequence in read.items()},
    )
    assert mapper.map_residue("first", "second", 110) == 10


# --- MUSCLE mode --------------------------------------------------------------


def test_muscle_runs_its_standard_align_mode(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    from kinship.alignment import msa as msa_module

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if "-output" in command:
            Path(command[command.index("-output") + 1]).write_text(">a\nAKG\n>b\nAKG\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(msa_module.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    msa_module.MSAAligner("muscle").align({"a": "AKG", "b": "AKG"})
    assert calls[-1][1] == "-align"


# --- A requested chain that is missing ----------------------------------------


def test_sequence_from_topology_warns_when_the_chain_is_missing(tmp_path):
    from kinship.alignment.sequence_utils import sequence_from_topology

    pdb = _chains_pdb(tmp_path / "b.pdb", [("B", DIMER_SEQ, 1, None)])
    with pytest.warns(UserWarning, match="chain 'A'"):
        read = sequence_from_topology(pdb, chain="A")
    assert read.protein == DIMER_SEQ


# --- WatCon: residue-water edges matched through the superposition pairing ----


def _protein_water_pdb(path, sequence, first_number, ca_xyz, water_xyz):
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    lines = [
        f"ATOM  {k + 1:5d}  CA  {ONE_TO_THREE[letter]} A{first_number + k:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        for k, (letter, (x, y, z)) in enumerate(zip(sequence, ca_xyz))
    ]
    for k, (x, y, z) in enumerate(water_xyz, start=1):
        lines.append(
            f"HETATM{len(lines) + 1:5d}  O   HOH W{k:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O"
        )
    path.write_text("\n".join(lines) + "\nEND\n")
    return str(path)


def _water_edge(residue_name, number, water_xyz, water_id=1):
    from kinship import Endpoint, Interaction, InteractionType

    return Interaction(
        Endpoint.from_residue(residue_name, number, chain="A"),
        Endpoint.from_residue(
            "HOH", 900 + water_id, chain="W",
            water_info={"water_id": water_id, "coordinate": [float(v) for v in water_xyz]},
        ),
        InteractionType.HBOND,
    )


def _watcon(tmp_path, structures):
    """structures: {id: (sequence, first_number, ca_xyz, water_xyz, contacts)}."""
    from kinship.core.contact_result import ContactResult
    from kinship.watcon.watcon_network import WatConNetwork

    watcon = WatConNetwork("edges")
    for structure_id, (sequence, first, ca_xyz, water_xyz, contacts) in structures.items():
        pdb = _protein_water_pdb(tmp_path / f"{structure_id}.pdb", sequence, first, ca_xyz, water_xyz)
        watcon.add_structure(
            structure_id,
            topology=pdb,
            contact_result=ContactResult(interactions=contacts, source_file=pdb),
        )
    return watcon


def _waters_near(point, seed):
    """Three waters at ``point`` and three 8 Å away.

    HDBSCAN labels everything noise when the waters form a single cluster,
    so each structure has a second, distant group.
    """
    rng = np.random.default_rng(seed)
    return np.vstack([
        point + rng.normal(scale=0.15, size=(3, 3)),
        point + np.array([8.0, 0.0, 0.0]) + rng.normal(scale=0.15, size=(3, 3)),
    ])


def test_watcon_matches_water_edges_of_homologs_by_aligned_residue(tmp_path):
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    core_xyz = _random_walk(len(CORE), seed=11)
    rotation, shift = _rotation(seed=12), np.array([20.0, -5.0, 9.0])
    rob_xyz = np.vstack([core_xyz @ rotation + shift,
                         300.0 + _random_walk(ROB_LENGTH - len(CORE), seed=13)])
    # A water beside MarA residue 45 (core index 40), the position of Rob residue 41.
    site = core_xyz[40] + np.array([0.0, 0.0, 3.0])
    mara_waters, rob_waters = _waters_near(site, 14), _waters_near(site, 15) @ rotation + shift
    mara_45, rob_41 = ONE_TO_THREE[CORE[40]], ONE_TO_THREE[ROB[40]]

    watcon = _watcon(tmp_path, {
        "mara": (CORE, CORE_FIRST_NUMBER, core_xyz, mara_waters,
                 [_water_edge(mara_45, 45, mara_waters[0])]),
        "rob": (ROB[:ROB_LENGTH], 1, rob_xyz, rob_waters,
                [_water_edge(rob_41, 41, rob_waters[0])]),
    })
    result = watcon.analyze_spatial_conservation(min_samples=2, min_conservation=1.0)

    residue_edges = {
        endpoint: score
        for edge, score in result.edge_conservation.items()
        for endpoint in edge[:-1]
        if endpoint[0] == "residue"
    }
    assert residue_edges == {("residue", mara_45, 45, "A"): 1.0}
    assert len(result.conserved_edges) == 1


def test_watcon_keeps_unaligned_residues_apart(tmp_path):
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    core_xyz = _random_walk(len(CORE), seed=21)
    rotation, shift = _rotation(seed=22), np.array([-7.0, 3.0, 12.0])
    rob_xyz = np.vstack([core_xyz @ rotation + shift,
                         300.0 + _random_walk(ROB_LENGTH - len(CORE), seed=23)])
    site = core_xyz[40] + np.array([0.0, 0.0, 3.0])
    mara_waters, rob_waters = _waters_near(site, 24), _waters_near(site, 25) @ rotation + shift
    # Rob residue 200 has no MarA counterpart; MarA residue 45 shares its number with Rob 45.
    watcon = _watcon(tmp_path, {
        "mara": (CORE, CORE_FIRST_NUMBER, core_xyz, mara_waters,
                 [_water_edge(ONE_TO_THREE[CORE[40]], 45, mara_waters[0])]),
        "rob": (ROB[:ROB_LENGTH], 1, rob_xyz, rob_waters,
                [_water_edge(ONE_TO_THREE[ROB[199]], 200, rob_waters[0]),
                 _water_edge(ONE_TO_THREE[ROB[44]], 45, rob_waters[1])]),
    })
    result = watcon.analyze_spatial_conservation(min_samples=2, min_conservation=1.0)
    endpoints = {endpoint for edge in result.edge_conservation for endpoint in edge[:-1]}
    assert ("unaligned", "rob", ONE_TO_THREE[ROB[199]], 200, "A") in endpoints
    # Rob 45 sits on MarA 49's column, so it is not MarA 45.
    assert ("residue", ONE_TO_THREE[CORE[44]], 49, "A") in endpoints
    assert result.conserved_edges == ()


def test_watcon_matches_a_point_mutant_by_number(tmp_path):
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    xyz = _random_walk(96, seed=31)
    site = xyz[40] + np.array([0.0, 0.0, 3.0])
    mutant = ROB[:40] + ("A" if ROB[40] != "A" else "G") + ROB[41:96]
    first_waters, second_waters = _waters_near(site, 32), _waters_near(site, 33)
    structures = {
        "wild_type": (ROB[:96], 1, xyz, first_waters,
                      [_water_edge(ONE_TO_THREE[ROB[40]], 41, first_waters[0])]),
        "mutant": (mutant, 1, xyz, second_waters,
                   [_water_edge(ONE_TO_THREE[mutant[40]], 41, second_waters[0])]),
    }
    result = _watcon(tmp_path, structures).analyze_spatial_conservation(
        min_samples=2, min_conservation=1.0
    )
    assert list(result.edge_conservation.values()) == [1.0]

    # Opting out compares residues by name, number and chain, as before.
    identity = _watcon(tmp_path, structures).analyze_spatial_conservation(
        min_samples=2, min_conservation=1.0, match_residues=False
    )
    assert sorted(identity.edge_conservation.values()) == [0.5, 0.5]


# --- Structure-based alignment (CE) --------------------------------------------

LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def _same_fold_unrelated_sequences(tmp_path):
    """An 80-residue fold, and a moved copy with a 6-residue insertion after index 39.

    The sequences are unrelated random letters, so only structure can pair them.
    Reference index i pairs with mobile index i (i < 40) or i + 6.
    """
    rng = np.random.default_rng(11)
    core = _random_walk(80, seed=21)
    insertion = core[39] + np.array([0.0, 0.0, 6.0]) + _random_walk(6, seed=22)
    mobile = np.vstack([core[:40], insertion, core[40:]]) + rng.normal(scale=0.3, size=(86, 3))
    mobile = mobile @ _rotation(seed=23) + np.array([20.0, -5.0, 9.0])
    reference_seq = "".join(rng.choice(list(LETTERS), 80))
    mobile_seq = "".join(rng.choice(list(LETTERS), 86))
    paths = {
        "reference": _ca_coords_pdb(tmp_path / "reference.pdb", reference_seq, 1, core),
        "mobile": _ca_coords_pdb(tmp_path / "mobile.pdb", mobile_seq, 101, mobile),
    }
    expected = {i: (i if i < 40 else i + 6) for i in range(80)}
    return core, mobile, paths, (reference_seq, mobile_seq), expected


def test_structure_pairs_follow_the_fold_not_the_sequence(tmp_path):
    from kinship.alignment.structure_alignment import structure_pairs

    core, mobile, _, sequences, expected = _same_fold_unrelated_sequences(tmp_path)
    pairs = structure_pairs(core, mobile)
    assert len(pairs) >= 76
    assert all(expected[i] == j for i, j in pairs)
    # A sequence alignment of the same pair finds almost none of them.
    by_sequence = pairwise_index_pairs(*sequences)
    assert sum(expected.get(i) == j for i, j in by_sequence) < 10


def test_structure_msa_gives_unpaired_residues_their_own_columns():
    from kinship.alignment.structure_alignment import _merge_onto_reference

    msa = _merge_onto_reference(
        {"ref": "ABCD", "one": "XABYD", "two": "ZCD"},
        {"one": [(0, 1), (1, 2), (3, 4)], "two": [(2, 1), (3, 2)]},
        "ref",
    )
    assert msa.sequences == {"ref": "-AB-C-D", "one": "XAB--YD", "two": "---ZC-D"}
    assert msa.method == "structure"


def test_kin_structure_alignment_conserves_contacts_across_unrelated_sequences(tmp_path):
    from kinship.core.contact_result import ContactResult
    from kinship.kin import KINNetwork

    _, _, paths, (reference_seq, mobile_seq), expected = _same_fold_unrelated_sequences(tmp_path)

    def contact(sequence, first_number, i, j):
        from kinship.alignment.sequence_utils import ONE_TO_THREE
        from kinship.core import Endpoint, Interaction, InteractionType

        return Interaction(
            Endpoint.from_residue(ONE_TO_THREE[sequence[i]], first_number + i, chain="A"),
            Endpoint.from_residue(ONE_TO_THREE[sequence[j]], first_number + j, chain="A"),
            InteractionType.HBOND,
        )

    kin = KINNetwork("fold")
    # Residues on either side of the insertion: numbers 10/60 in the reference, 110/166 in the copy.
    kin.add_result("reference", ContactResult(
        interactions=[contact(reference_seq, 1, 9, 59)], source_file=paths["reference"]
    ))
    kin.add_result("mobile", ContactResult(
        interactions=[contact(mobile_seq, 101, expected[9], expected[59])], source_file=paths["mobile"]
    ))
    kin.align(aligner="structure")

    assert kin.metadata["alignment_method"] == "structure"
    (conserved,) = kin.find_conserved_interactions(min_conservation=1.0)
    assert conserved.metadata["structures"] == ["mobile", "reference"]
    projected = kin.find_conserved_interactions(min_conservation=1.0, structure="mobile")
    assert {projected[0].endpoint1.number, projected[0].endpoint2.number} == {110, 166}


# --- Finding MUSCLE -------------------------------------------------------------


def _no_muscle(monkeypatch, tmp_path):
    """No MUSCLE on PATH or next to the running Python."""
    import sys

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))


def test_loading_an_alignment_does_not_need_muscle(tmp_path, monkeypatch):
    from kinship.alignment.msa import MSAAligner

    _no_muscle(monkeypatch, tmp_path)
    fasta = tmp_path / "family.fasta"
    fasta.write_text(">a\nAK-G\n>b\nAKLG\n")

    msa = MSAAligner().load(str(fasta))

    assert msa.sequences == {"a": "AK-G", "b": "AKLG"}


def test_aligning_without_muscle_says_where_it_looked(tmp_path, monkeypatch):
    from kinship.alignment.msa import MSAAligner

    _no_muscle(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError, match="not found on PATH or next to"):
        MSAAligner().align({"a": "AKG", "b": "AKG"})


def test_muscle_next_to_python_is_found_without_path(tmp_path, monkeypatch):
    """A conda environment's MUSCLE works even when the environment is not activated."""
    from kinship.alignment.msa import MSAAligner

    _no_muscle(monkeypatch, tmp_path)
    muscle = tmp_path / "muscle"
    muscle.write_text("#!/bin/sh\necho 'muscle 5.1'\n")
    muscle.chmod(0o755)

    assert MSAAligner()._check_muscle() == str(muscle)


# --- Nucleic acid: its own alignment block after the protein -----------------

DNA = "GATTACAGATTACA"


def _complex_pdb(path, protein_first, dna, dna_first, protein_xyz=None):
    """Rob 1-60 as CAs on chain A, and ``dna`` as C4' atoms on chain B, 10 Å away."""
    from kinship.alignment.sequence_utils import ONE_TO_THREE

    lines = []
    for k, letter in enumerate(DIMER_SEQ):
        x, y, z = protein_xyz[k] if protein_xyz is not None else (3.8 * k, 0.0, 0.0)
        lines.append(
            f"ATOM  {len(lines) + 1:5d}  CA  {ONE_TO_THREE[letter]} A{protein_first + k:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    for k, letter in enumerate(dna):
        lines.append(
            f"ATOM  {len(lines) + 1:5d}  C4' {'D' + letter:>3} B{dna_first + k:4d}    "
            f"{6.5 * k:8.3f}{10.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        )
    path.write_text("\n".join(lines) + "\nEND\n")
    return str(path)


def _residue_contact(first, second, kind=None):
    """``first``/``second``: (residue name, number, chain); main-chain parts."""
    from kinship import Endpoint, Interaction, InteractionType

    return Interaction(
        Endpoint.from_residue(*first[:2], chain=first[2], part="mc"),
        Endpoint.from_residue(*second[:2], chain=second[2], part="mc"),
        kind or InteractionType.HBOND,
    )


def test_sequence_from_topology_reads_protein_and_nucleic_blocks(tmp_path):
    from kinship.alignment.sequence_utils import sequence_from_topology

    pdb = _complex_pdb(tmp_path / "complex.pdb", 1, DNA, 1)
    read = sequence_from_topology(pdb, chain="A")
    assert (read.protein, read.nucleic) == (DIMER_SEQ, DNA)
    assert read.residue_map[len(DIMER_SEQ) + 1] == ("DG", 1, "B")
    assert len(read.protein_map) == len(DIMER_SEQ)
    # Selected out of order, each kind still forms its own block.
    selected = sequence_from_topology(pdb, selection=["chainID B and resid 8:14", "chainID A and resid 1:5"])
    assert (selected.protein, selected.nucleic) == (DIMER_SEQ[:5], DNA[7:])


def test_nucleic_pairwise_alignment_scores_u_as_t():
    assert pairwise_index_pairs("GAUUACA", "GATTACA", nucleic=True) == [(k, k) for k in range(7)]


def test_kin_aligns_protein_and_dna_in_separate_blocks(tmp_path):
    from kinship import InteractionType
    from kinship.kin.kin_network import KINNetwork

    # y: the protein renumbered from 101, and two extra nucleotides at the DNA's 5' end.
    kin = KINNetwork()
    kin.add_structure("x", [
        _residue_contact(("ASP", 10, "A"), ("DA", 5, "B")),
        _residue_contact(("DT", 3, "B"), ("DA", 12, "B"), InteractionType.BASE_PAIR),
    ], topology=_complex_pdb(tmp_path / "x.pdb", 1, DNA, 1))
    kin.add_structure("y", [
        _residue_contact(("ASP", 110, "A"), ("DA", 7, "B")),
        _residue_contact(("DT", 5, "B"), ("DA", 14, "B"), InteractionType.BASE_PAIR),
    ], topology=_complex_pdb(tmp_path / "y.pdb", 101, "CC" + DNA, 1))
    kin.align()
    assert kin.metadata["alignment_method"] == "pairwise; nucleic acid: pairwise"
    assert kin.alignment.column("x", 1, chain="B") > len(DIMER_SEQ)
    assert kin.alignment.column("x", 5, chain="B") == kin.alignment.column("y", 7, chain="B")
    assert len(kin.shared_contacts(min_structures=2)) == 2


def test_subtract_measures_a_nucleotide_in_its_own_chain(tmp_path):
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    kin.add_structure("x", [_residue_contact(("ASP", 10, "A"), ("DA", 5, "B"))],
                      topology=_complex_pdb(tmp_path / "x.pdb", 1, DNA, 1))
    kin.add_structure("y", [], topology=_complex_pdb(tmp_path / "y.pdb", 1, DNA, 1))
    kin.align()
    contact = kin.subtract("x", "y").contacts[0]
    # CA of A10 at (34.2, 0, 0); C4' of B5 at (26, 10, 0), not chain A's residue 5.
    assert contact["b_distance"] == pytest.approx(np.hypot(34.2 - 26.0, 10.0), abs=1e-3)


def test_structure_aligner_aligns_nucleic_acid_by_sequence(tmp_path):
    from kinship.kin.kin_network import KINNetwork

    xyz = _random_walk(len(DIMER_SEQ), seed=4)
    kin = KINNetwork()
    kin.add_structure("x", [], topology=_complex_pdb(tmp_path / "x.pdb", 1, DNA, 1, xyz))
    kin.add_structure("y", [], topology=_complex_pdb(tmp_path / "y.pdb", 101, DNA, 1, xyz))
    kin.align(aligner="structure")
    assert kin.metadata["alignment_method"] == "structure; nucleic acid: pairwise"
    assert kin.alignment.column("x", 1, chain="A") == kin.alignment.column("y", 101, chain="A")
    assert kin.alignment.column("x", 3, chain="B") == kin.alignment.column("y", 3, chain="B")

    nucleic_only = KINNetwork()
    for name in ("x", "y"):
        path = tmp_path / f"{name}_dna.pdb"
        path.write_text("".join(
            line + "\n" for line in (tmp_path / f"{name}.pdb").read_text().splitlines() if "C4'" in line
        ) + "END\n")
        nucleic_only.add_structure(name, [], topology=str(path))
    with pytest.raises(ValueError, match="aligner='structure'"):
        nucleic_only.align(aligner="structure")
