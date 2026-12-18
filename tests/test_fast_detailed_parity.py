"""Fast and detailed trajectory analysis must agree on the same protein trajectory.

With binary scoring, ``min_mean_score=0.0`` on the fast path, and
``merge_types=True`` on the detailed path, both give one contact per residue
pair. They must find the same pairs, present on the same frames, with the
same interaction types on every frame, and so the same labels.

The adk trajectory is a GROMACS system: its C-terminal oxygens are O1/O2 and
its N-terminus carries H1/H2/H3, and Cys77 donates a thiol H-bond (S-H is
longer than the usual 1.2 Å donor-hydrogen cutoff); each once split the two
paths. Waters are
left out: detailed water contacts are hydrogen bonds only, by design.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "baseline"))

pytest.importorskip("MDAnalysisTests")

from modes import structure_files  # noqa: E402

from kinship.core.type_bits import TYPES_CHANNEL, decode_type_bits, summary_type  # noqa: E402

# Every frame: a sparser stride missed a thiol H-bond the detailed path found.
STRIDE = 1


@pytest.fixture(scope="module")
def both_paths(tmp_path_factory):
    from kinship import ContactAnalyzer

    workdir = tmp_path_factory.mktemp("parity")
    topology, trajectory = structure_files("adk", workdir)
    fast = ContactAnalyzer(scoring="binary").analyze(
        topology, trajectory, stride=STRIDE, min_mean_score=0.0, scratch_dir=str(workdir)
    )
    detailed = ContactAnalyzer(scoring="binary").analyze(
        topology, trajectory, stride=STRIDE, fast=False, merge_types=True
    )
    return _by_pair(fast), _by_pair(detailed)


def _by_pair(result):
    """Residue pair -> (interaction, presence per frame, type bits per frame)."""
    bits = result.score_channels[TYPES_CHANNEL]
    table = {}
    for column, interaction in enumerate(result.interactions):
        ends = sorted(
            (str(endpoint.chain), int(endpoint.number), str(endpoint.name))
            for endpoint in (interaction.endpoint1, interaction.endpoint2)
        )
        pair = tuple(ends)
        assert pair not in table, f"two contacts for {pair}"
        table[pair] = (
            interaction,
            result.scores.iloc[:, column].to_numpy() > 0,
            bits.iloc[:, column].to_numpy(),
        )
    return table


def _label(pair) -> str:
    return "-".join(f"{name}{number}{chain}" for chain, number, name in pair)


def test_same_residue_pairs(both_paths):
    fast, detailed = both_paths
    assert len(fast) > 100
    only_fast = sorted(_label(pair) for pair in fast.keys() - detailed.keys())
    only_detailed = sorted(_label(pair) for pair in detailed.keys() - fast.keys())
    assert not only_fast and not only_detailed, (
        f"only fast: {only_fast[:10]}; only detailed: {only_detailed[:10]}"
    )


def test_same_frames_present(both_paths):
    fast, detailed = both_paths
    differing = [
        _label(pair)
        for pair in fast.keys() & detailed.keys()
        if not np.array_equal(fast[pair][1], detailed[pair][1])
    ]
    assert not differing, f"presence differs for {sorted(differing)[:10]}"


def test_same_types_on_every_frame(both_paths):
    fast, detailed = both_paths
    differing = []
    for pair in sorted(fast.keys() & detailed.keys()):
        for frame, (one, other) in enumerate(zip(fast[pair][2], detailed[pair][2])):
            if one != other:
                differing.append(
                    f"{_label(pair)} frame {frame}: fast "
                    f"{[kind.value for kind in decode_type_bits(one)]}, detailed "
                    f"{[kind.value for kind in decode_type_bits(other)]}"
                )
    assert not differing, "\n".join(differing[:10])


@pytest.mark.parametrize("ignore_vdw", [False, True])
def test_same_labels(both_paths, ignore_vdw):
    fast, detailed = both_paths
    differing = [
        f"{_label(pair)}: fast {summary_type(fast[pair][2], ignore_vdw).value}, "
        f"detailed {summary_type(detailed[pair][2], ignore_vdw).value}"
        for pair in sorted(fast.keys() & detailed.keys())
        if summary_type(fast[pair][2], ignore_vdw) != summary_type(detailed[pair][2], ignore_vdw)
    ]
    assert not differing, "\n".join(differing[:10])
    if not ignore_vdw:
        mislabelled = [
            _label(pair)
            for pair in fast
            if fast[pair][0].interaction_type != summary_type(fast[pair][2])
        ]
        assert not mislabelled, f"fast label is not the summary of its bits: {mislabelled[:10]}"
