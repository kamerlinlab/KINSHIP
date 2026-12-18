"""Per-frame interaction types: bits, labels, fast atom roles, and merged detailed rows."""

import numpy as np
import pandas as pd
import pytest

from kinship.core.interaction_types import InteractionType
from kinship.core.type_bits import (
    TYPE_BITS,
    TYPES_CHANNEL,
    decode_type_bits,
    summary_type,
    type_fractions,
    with_vdw_fallback,
)

HB = TYPE_BITS[InteractionType.HBOND]
HYD = TYPE_BITS[InteractionType.HYDROPHOBIC]
SB = TYPE_BITS[InteractionType.SALT_BRIDGE]
PIPI = TYPE_BITS[InteractionType.PI_PI]
VDW = TYPE_BITS[InteractionType.VDW]


def test_label_is_the_type_that_tops_the_most_frames():
    # One H-bond frame among mostly hydrophobic and van der Waals frames.
    bits = np.array([HB, HYD, HYD, VDW, VDW, VDW, 0])
    assert summary_type(bits) == InteractionType.VDW
    assert summary_type(bits, ignore_vdw=True) == InteractionType.HYDROPHOBIC


def test_frame_with_two_types_counts_once_for_its_top_type():
    bits = np.array([HB | HYD, HYD, HB | HYD])
    assert summary_type(bits) == InteractionType.HBOND
    top = type_fractions(bits)
    assert top[InteractionType.HBOND] == pytest.approx(2 / 3)
    assert top[InteractionType.HYDROPHOBIC] == pytest.approx(1 / 3)
    assert sum(top.values()) == pytest.approx(1.0)
    assert type_fractions(bits, count="any")[InteractionType.HYDROPHOBIC] == pytest.approx(1.0)


def test_tie_goes_to_the_higher_priority_and_vdw_only_label_stays():
    assert summary_type(np.array([HYD, HB])) == InteractionType.HBOND
    assert summary_type(np.array([VDW, VDW]), ignore_vdw=True) == InteractionType.VDW
    assert summary_type(np.array([0, 0])) is None


def test_vdw_is_set_only_on_present_frames_without_a_specific_type():
    bits = with_vdw_fallback(np.array([HB | VDW, 0, 0]), np.array([True, True, False]))
    assert bits.tolist() == [HB, VDW, 0]
    assert decode_type_bits(HB | HYD) == [InteractionType.HBOND, InteractionType.HYDROPHOBIC]


def _universe(lines):
    from MDAnalysis import Universe
    import io

    return Universe(io.StringIO("".join(lines) + "END\n"), format="PDB")


def _atom(serial, name, resname, resid, x, y=0.0, z=0.0):
    element = name[0]
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:3s} A{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}\n"
    )


def test_roles_leave_main_chain_out_except_the_c_terminal_carboxylate():
    from kinship.contacts.fast.roles import ROLE_HYDROPHOBIC, ROLE_NEGATIVE, ROLE_POSITIVE, atom_role_bits

    universe = _universe([
        _atom(1, "N", "LEU", 1, 0.0),
        _atom(2, "CA", "LEU", 1, 1.0),
        _atom(3, "C", "LEU", 1, 2.0),
        _atom(4, "O", "LEU", 1, 3.0),
        _atom(5, "CB", "LEU", 1, 4.0),
        _atom(6, "CD1", "LEU", 1, 5.0),
        _atom(7, "NZ", "LYS", 2, 6.0),
        _atom(8, "CB", "LYS", 2, 7.0),
        _atom(9, "O", "GLY", 3, 8.0),
        _atom(10, "OXT", "GLY", 3, 9.0),
        _atom(11, "C", "GLY", 3, 10.0),
    ])
    roles = dict(zip(
        [f"{atom.resname}{atom.resid}:{atom.name}" for atom in universe.atoms],
        atom_role_bits(universe.atoms).tolist(),
    ))
    assert roles["LEU1:N"] == roles["LEU1:CA"] == roles["LEU1:C"] == roles["LEU1:O"] == 0
    assert roles["LEU1:CB"] == roles["LEU1:CD1"] == ROLE_HYDROPHOBIC
    assert roles["LYS2:NZ"] == ROLE_POSITIVE
    assert roles["LYS2:CB"] == 0  # Lys is not a hydrophobic residue
    assert roles["GLY3:O"] == roles["GLY3:OXT"] == ROLE_NEGATIVE
    assert roles["GLY3:C"] == 0


@pytest.mark.parametrize("names", [("O1", "O2"), ("OC1", "OC2"), ("OT1", "OT2")])
def test_c_terminal_oxygens_are_charged_whatever_their_force_field_name(names):
    from kinship.contacts.fast.roles import ROLE_NEGATIVE, atom_role_bits

    universe = _universe([
        _atom(1, "N", "GLY", 214, 0.0),
        _atom(2, "CA", "GLY", 214, 1.0),
        _atom(3, "C", "GLY", 214, 2.0),
        _atom(4, names[0], "GLY", 214, 3.0),
        _atom(5, names[1], "GLY", 214, 4.0),
    ])
    assert atom_role_bits(universe.atoms).tolist() == [0, 0, 0, ROLE_NEGATIVE, ROLE_NEGATIVE]


def _n_terminal_system():
    """Met1 (charged N-terminus, H1-H3) 3.0 Å from Asp10 OD1, and a water whose hydrogens are H1/H2."""
    return _universe([
        _atom(1, "N", "MET", 1, 0.0),
        _atom(2, "H1", "MET", 1, -0.5, 0.8),
        _atom(3, "H2", "MET", 1, -0.5, -0.8),
        _atom(4, "H3", "MET", 1, -0.9, 0.0),
        _atom(5, "CA", "MET", 1, 1.5),
        _atom(6, "OD1", "ASP", 10, 0.0, 3.0),
        _atom(7, "CG", "ASP", 10, 0.0, 4.2),
        _atom(8, "OW", "HOH", 20, 10.0),
        _atom(9, "H1", "HOH", 20, 10.6),
        _atom(10, "H2", "HOH", 20, 9.4),
    ])


def test_charged_n_terminus_is_positive_but_a_water_is_not():
    from kinship.contacts.fast.roles import ROLE_POSITIVE, atom_role_bits

    universe = _n_terminal_system()
    heavy = universe.select_atoms("not name H*")
    roles = dict(zip([f"{a.resname}:{a.name}" for a in heavy], atom_role_bits(heavy).tolist()))
    assert roles["MET:N"] == ROLE_POSITIVE
    assert roles["MET:CA"] == 0
    assert roles["HOH:OW"] == 0


def test_detailed_salt_bridge_with_a_charged_n_terminus():
    from kinship.contacts.detectors.salt_bridge import SaltBridgeDetector

    found = SaltBridgeDetector().detect(1, 10, _n_terminal_system())
    assert found is not None
    [bridge] = found
    parts = {endpoint.name: endpoint.part for endpoint in (bridge.endpoint1, bridge.endpoint2)}
    assert parts == {"MET": "mc", "ASP": "sc"}
    assert bridge.distance == pytest.approx(3.0, abs=0.01)
    assert SaltBridgeDetector(include_n_terminal=False).detect(1, 10, _n_terminal_system()) is None


def test_detailed_detectors_read_gromacs_terminal_names():
    from kinship.chemistry.registry import MAIN_CHAIN_PART_ATOMS
    from kinship.contacts.hydrogen_utils import BACKBONE_H_DONORS

    assert {"O1", "O2", "OC1", "OT2", "OXT"} <= MAIN_CHAIN_PART_ATOMS
    assert {"H1", "H2", "H3", "HT1"} <= set(BACKBONE_H_DONORS["N"])


def test_fast_acceptors_leave_out_nitrogens_with_hydrogens():
    from MDAnalysis import Universe
    import io

    from kinship.contacts.fast.hbonds import hbond_selections

    # Gln amide NE2 (two H, charge -0.9) donates only; an unprotonated His NE2 accepts.
    pdb = (
        _atom(1, "NE2", "GLN", 1, 0.0)
        + _atom(2, "HE21", "GLN", 1, 1.0)
        + _atom(3, "HE22", "GLN", 1, 0.0, 1.0)
        + _atom(4, "NE2", "HIE", 5, 6.0)
        + _atom(5, "OE1", "GLN", 1, 0.0, 0.0, 3.0)
        + "END\n"
    )
    universe = Universe(io.StringIO(pdb), format="PDB")
    universe.add_TopologyAttr("charges", [-0.9, 0.4, 0.4, -0.6, -0.6])
    universe.add_TopologyAttr("masses", [14.0, 1.0, 1.0, 14.0, 16.0])
    _, _, acceptors = hbond_selections(universe, "all")
    names = [f"{atom.resname}:{atom.name}" for atom in universe.select_atoms(acceptors)]
    assert names == ["GLN:OE1", "HIE:NE2"] or sorted(names) == ["GLN:OE1", "HIE:NE2"]


def test_pair_flags_need_side_chain_carbons_or_charged_atoms():
    from kinship.contacts.fast.roles import ROLE_HYDROPHOBIC, ROLE_NEGATIVE, ROLE_POSITIVE

    # Residue 1 and 5: carbons 3.8 Å apart (hydrophobic). 1 and 9: main-chain only.
    # 9 and 13: positive and negative atoms 3.0 Å apart (salt bridge).
    positions = np.array([
        [0.0, 0.0, 0.0], [3.8, 0.0, 0.0],
        [0.0, 3.5, 0.0], [0.0, 30.0, 0.0],
        [0.0, 30.0, 3.0],
    ])
    resids = np.array([1, 5, 9, 9, 13])
    roles = np.array([ROLE_HYDROPHOBIC, ROLE_HYDROPHOBIC, 0, ROLE_POSITIVE, ROLE_NEGATIVE])
    first, second, _, _, _, _, flags, _ = score_residue_pairs_with_roles(positions, resids, roles)
    found = {(int(a), int(b)): int(f) for a, b, f in zip(first, second, flags)}
    assert found[(1, 5)] == HYD
    assert found[(1, 9)] == 0
    assert found[(9, 13)] == SB


def score_residue_pairs_with_roles(positions, resids, roles):
    from kinship.contacts.fast.pairs import score_residue_pairs
    from kinship.contacts.scorers import BinaryScorer

    return score_residue_pairs(
        positions, resids, np.unique(resids), 3, BinaryScorer(), None, roles
    )


class _Analyzer:
    class scorer:
        name = "binary"


def _fast_result(traces, hbond_frames, n_frames, ignore_vdw=False, pipi=None):
    from MDAnalysis import Universe
    import io

    from kinship.contacts.fast.result_builder import build_fast_result

    universe = Universe(io.StringIO(
        _atom(1, "CA", "TRP", 20, 0.0) + _atom(2, "CA", "LEU", 30, 5.0) + "END\n"
    ), format="PDB")
    return build_fast_result(
        analyzer=_Analyzer(),
        universe=universe,
        source_file="x.pdb",
        first_res=1,
        last_res=30,
        n_frames=n_frames,
        stride=1,
        trajectory_length=n_frames,
        include_waters=False,
        water_mode="individual",
        residue_names={20: "TRP", 30: "LEU"},
        protein_resids=np.array([20, 30]),
        hbond_map={(20, 30): (1, 1)} if hbond_frames else {},
        hbond_frames=hbond_frames,
        all_contact_scores=traces,
        clustered_contact_scores={},
        clustered_pair_to_water_resids={},
        clustered_hbond_pairs=set(),
        cluster_centers_dict={},
        pipi_detections=pipi or {},
        catpi_detections={},
        ignore_vdw_in_label=ignore_vdw,
    )


def _trace(scores, flags):
    from kinship.contacts.fast.hits import PairTrace

    scores = np.asarray(scores, dtype=np.float32)
    trace = PairTrace(float(scores.sum()), 3.5, scores)
    trace.flags = np.asarray(flags, dtype=np.uint16)
    return trace


def test_fast_label_follows_the_frames_not_one_hbond_frame():
    trace = _trace([1, 1, 1, 1, 1, 1, 0], [0, HYD, HYD, 0, 0, 0, 0])
    result = _fast_result({(20, 30): trace}, {(20, 30): np.array([0])}, 7)
    [interaction] = result.interactions
    assert interaction.interaction_type == InteractionType.VDW
    bits = result.score_channels[TYPES_CHANNEL].iloc[:, 0].tolist()
    assert bits == [HB, HYD, HYD, VDW, VDW, VDW, 0]

    labelled = _fast_result({(20, 30): trace}, {(20, 30): np.array([0])}, 7, ignore_vdw=True)
    assert labelled.interactions[0].interaction_type == InteractionType.HYDROPHOBIC


def test_fast_pipi_frames_join_the_contact_bits():
    from kinship.contacts.fast.hits import PairTrace

    contact = _trace([1, 1, 1], [0, 0, 0])
    pipi = PairTrace(2.0, 3.8, np.array([1, 1, 0], dtype=np.float32))
    result = _fast_result({(20, 30): contact}, {}, 3, pipi={(20, 30): pipi})
    assert result.interactions[0].interaction_type == InteractionType.PI_PI
    assert result.score_channels[TYPES_CHANNEL].iloc[:, 0].tolist() == [PIPI, PIPI, VDW]


def test_result_helpers_timeline_fractions_and_relabel(tmp_path):
    from kinship.core.contact_result import ContactResult

    trace = _trace([1, 1, 1, 1, 0], [HYD, HYD, 0, 0, 0])
    result = _fast_result({(20, 30): trace}, {(20, 30): np.array([0])}, 5)
    timeline = result.type_timeline(res1_num=20, res2_num=30, all_types=True)
    assert timeline.tolist() == ["hbond+hydrophobic", "hydrophobic", "vdw", "vdw", ""]
    fractions = result.type_fractions()
    assert fractions.iloc[0]["hbond"] == pytest.approx(0.25)
    assert fractions.iloc[0]["vdw"] == pytest.approx(0.5)

    assert result.interactions[0].interaction_type == InteractionType.VDW
    relabelled = result.relabel_types(ignore_vdw=True)
    assert relabelled.interactions[0].interaction_type == InteractionType.HBOND  # tie with hydrophobic
    assert list(relabelled.score_channels[TYPES_CHANNEL].columns) == [
        relabelled.interactions[0].key.to_token()
    ]

    path = tmp_path / "types.h5"
    relabelled.save(path)
    loaded = ContactResult.load(path)
    np.testing.assert_array_equal(
        loaded.score_channels[TYPES_CHANNEL].to_numpy(),
        relabelled.score_channels[TYPES_CHANNEL].to_numpy(),
    )


def _row(type_, part1, part2, distance):
    from kinship.core.endpoints import Endpoint
    from kinship.core.interaction import Interaction

    return Interaction(
        Endpoint.from_residue("TRP", 20, part=part1),
        Endpoint.from_residue("HL4", 281, part=part2),
        type_,
        distance=distance,
    )


def test_merged_detailed_rows_become_one_contact_per_pair():
    from kinship.contacts.fast.result_builder import merge_detailed_by_pair

    rows = [
        _row(InteractionType.HBOND, "sc", "whole", 2.9),
        _row(InteractionType.HYDROPHOBIC, "sc", "whole", 3.6),
        _row(InteractionType.VDW, "mc", "whole", 3.9),
    ]
    scores = pd.DataFrame(
        [[1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0, 0, 0]],
        columns=[row.key.to_token() for row in rows],
        dtype=float,
    )
    merged, merged_scores, bits = merge_detailed_by_pair(rows, scores)
    assert len(merged) == 1
    [contact] = merged
    assert contact.interaction_type == InteractionType.VDW
    # Parts come from the labelled type's rows only, as on the fast path.
    parts = {endpoint.name: endpoint.part for endpoint in (contact.endpoint1, contact.endpoint2)}
    assert parts == {"TRP": "mc", "HL4": "whole"}
    assert contact.distance == pytest.approx(2.9)
    assert merged_scores.iloc[:, 0].tolist() == [1, 1, 1, 1, 0]
    assert bits.iloc[:, 0].tolist() == [HB | HYD, HYD, VDW, VDW, 0]

    specific, _, _ = merge_detailed_by_pair(rows, scores, ignore_vdw=True)
    assert specific[0].interaction_type == InteractionType.HBOND
    parts = {endpoint.name: endpoint.part for endpoint in (specific[0].endpoint1, specific[0].endpoint2)}
    assert parts == {"TRP": "sc", "HL4": "whole"}


def test_merged_parts_become_wc_when_rows_of_the_label_disagree():
    from kinship.contacts.fast.result_builder import merge_detailed_by_pair

    rows = [
        _row(InteractionType.HBOND, "mc", "whole", 2.9),
        _row(InteractionType.HBOND, "sc", "whole", 3.0),
        _row(InteractionType.VDW, "sc", "whole", 3.9),
    ]
    scores = pd.DataFrame(
        [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]],
        columns=[row.key.to_token() for row in rows],
        dtype=float,
    )
    [contact], _, _ = merge_detailed_by_pair(rows, scores)
    assert contact.interaction_type == InteractionType.HBOND
    assert {contact.endpoint1.part, contact.endpoint2.part} == {"wc", "whole"}


def test_fast_vdw_parts_come_from_frames_with_no_specific_type():
    """Main chain touches only on hydrophobic frames, so the vdw contact is side chain, as in detailed."""
    from kinship.contacts.fast.hits import pack_parts
    from kinship.contacts.fast.pairs import PART_BITS

    mc, sc = PART_BITS["mc"], PART_BITS["sc"]
    trace = _trace([1, 1, 1, 1, 1, 0], [HYD, 0, 0, 0, 0, 0])
    trace.parts = (mc | sc, mc | sc)
    trace.frame_parts = np.array(
        [pack_parts((mc | sc, mc | sc))] + [pack_parts((sc, sc))] * 4 + [0], dtype=np.uint8
    )
    [interaction] = _fast_result({(20, 30): trace}, {}, 6).interactions
    assert interaction.interaction_type == InteractionType.VDW
    assert (interaction.endpoint1.part, interaction.endpoint2.part) == ("sc", "sc")

    # Without per-frame parts the contact keeps the parts of every frame.
    trace.frame_parts = None
    [interaction] = _fast_result({(20, 30): trace}, {}, 6).interactions
    assert (interaction.endpoint1.part, interaction.endpoint2.part) == ("wc", "wc")


def test_merge_options_warn_where_they_do_nothing():
    from kinship.contacts.options import AnalysisOptions

    with pytest.warns(UserWarning, match="merge_types has no effect in individual"):
        AnalysisOptions(merge_types=True).warn_unused("individual")
    with pytest.warns(UserWarning, match="ignore_vdw_in_label has no effect in detailed"):
        AnalysisOptions(fast=False, ignore_vdw_in_label=True).warn_unused("detailed")
