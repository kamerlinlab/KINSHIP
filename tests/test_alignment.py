"""Pairwise sequence alignment, including a short protein against a longer homolog."""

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


def test_pairwise_msa_keeps_original_letters():
    msa = pairwise_msa({"a": MARA[:50] + "J" + MARA[50:], "b": MARA})
    assert "J" in msa.get_sequence("a")
    assert msa.method == "pairwise"
