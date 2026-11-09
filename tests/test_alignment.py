"""Pairwise sequence alignment, including a short protein against a longer homolog."""

import numpy as np
import pytest

from kinship.alignment.msa import pairwise_msa
from kinship.alignment.structural import _pair_indices_by_sequence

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
    return _pair_indices_by_sequence(first, second)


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
    from kinship.alignment.structural import superposition_transform

    reference, mobile, core_xyz, rob_xyz = _offset_homolog_pdbs(tmp_path)
    rotation, translation = superposition_transform(reference, mobile)
    placed = rob_xyz[: len(CORE)] @ rotation + translation
    np.testing.assert_allclose(placed, core_xyz, atol=1e-3)


def test_structural_aligner_pairs_homologs_by_sequence(tmp_path):
    from kinship.alignment.structural import StructuralAligner

    reference, mobile, _, _ = _offset_homolog_pdbs(tmp_path)
    result = StructuralAligner().align(reference, mobile)
    assert result.aligned_pairs == [(CORE_FIRST_NUMBER + k, 1 + k) for k in range(len(CORE))]
    assert result.rmsd < 1e-3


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
    from kinship.alignment.structural import StructuralAligner, superposition_transform

    reference, mobile, xyz, moved, keep = _same_protein_pdbs(tmp_path)
    rotation, translation = superposition_transform(reference, mobile)
    np.testing.assert_allclose(moved @ rotation + translation, xyz, atol=1e-3)
    result = StructuralAligner().align(reference, mobile)
    assert result.aligned_pairs == [(k + 1, k + 1) for k in keep]


def test_pairwise_msa_keeps_original_letters():
    msa = pairwise_msa({"a": MARA[:50] + "J" + MARA[50:], "b": MARA})
    assert "J" in msa.get_sequence("a")
    assert msa.method == "pairwise"
