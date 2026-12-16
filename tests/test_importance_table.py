"""Tests for ranked importance tables and the merging of overlapping contacts."""

import numpy as np
import pandas as pd
import pytest

from kinship.analysis.importance_table import build_importance_table, member_tokens
from kinship.core.contact_result import ContactResult
from kinship.core.endpoints import Endpoint
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.kif import KIFNetwork
from kinship.watcon.watcon_network import WatConNetwork

TARGET = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])


def contact(res1, num1, part1, res2, num2, part2, kind):
    return Interaction(
        Endpoint.from_residue(res1, num1, chain="A", part=part1),
        Endpoint.from_residue(res2, num2, chain="B", part=part2),
        kind,
    )


ARG_PHOSPHATE_SB = contact("ARG", 90, "sc", "DT", 305, "bb", InteractionType.SALT_BRIDGE)
ARG_PHOSPHATE_HB = contact("ARG", 90, "sc", "DT", 305, "bb", InteractionType.HBOND)
ARG_BASE_HB = contact("ARG", 90, "sc", "DT", 305, "bs", InteractionType.HBOND)
LYS_PHOSPHATE_SB = contact("LYS", 58, "sc", "DG", 306, "bb", InteractionType.SALT_BRIDGE)
LYS_PHOSPHATE_VDW = contact("LYS", 58, "sc", "DG", 306, "bb", InteractionType.VDW)

PATTERNS = {
    # Forms as the target grows; the hydrogen bond is the salt bridge minus one frame.
    ARG_PHOSPHATE_SB: [0, 0, 0, 0, 1, 1, 1, 1],
    ARG_PHOSPHATE_HB: [0, 0, 0, 0, 0, 1, 1, 1],
    # Same residues, different part: its own contact.
    ARG_BASE_HB: [1, 1, 1, 0, 0, 0, 0, 0],
    # vdW is recorded only in the frames without the salt bridge.
    LYS_PHOSPHATE_SB: [1, 1, 0, 0, 0, 0, 1, 0],
    LYS_PHOSPHATE_VDW: [0, 0, 1, 1, 1, 1, 0, 1],
}


def kif_network(target=TARGET, target_type="continuous"):
    interactions = list(PATTERNS)
    scores = pd.DataFrame({i.key.to_token(): PATTERNS[i] for i in interactions}, dtype=float)
    kif = KIFNetwork("merge")
    kif.add_result("trajectory", ContactResult(interactions, scores, scoring_type="binary"))
    kif.target_values = np.asarray(target)
    kif.target_type = target_type
    return kif


def token(interaction):
    return interaction.key.to_token()


def row_with(table, interaction):
    return table[table["interaction"].str.contains(token(interaction), regex=False)].iloc[0]


def test_overlapping_specific_contacts_share_a_row():
    kif = kif_network()
    scores = kif.calculate_importance_scores("correlation")
    table = kif.importance_table()

    row = row_with(table, ARG_PHOSPHATE_SB)
    assert row["interaction_type"] == "saltbridge+hbond"
    assert row["interaction"] == f"{token(ARG_PHOSPHATE_SB)};{token(ARG_PHOSPHATE_HB)}"
    assert row["score"] == pytest.approx(scores[token(ARG_PHOSPHATE_SB)])
    assert row["member_scores"] == (
        f"{scores[token(ARG_PHOSPHATE_SB)]:.4f}+{scores[token(ARG_PHOSPHATE_HB)]:.4f}"
    )
    assert (row["res1_name"], row["res1_part"], row["res2_name"], row["res2_part"]) == (
        "ARG", "sc", "DT", "bb"
    )


def test_vdw_and_other_parts_stay_separate():
    table = kif_network().importance_table()

    assert len(table) == 4   # five contacts, one merged pair
    assert row_with(table, LYS_PHOSPHATE_VDW)["interaction_type"] == "vdw"
    assert row_with(table, LYS_PHOSPHATE_SB)["interaction_type"] == "saltbridge"
    assert row_with(table, ARG_BASE_HB)["interaction_type"] == "hbond"


def test_without_merging_each_contact_is_a_row():
    table = kif_network().importance_table(merge_overlapping=False)

    assert len(table) == len(PATTERNS)
    assert not table["interaction"].str.contains(";").any()
    assert (table["interaction_type"].str.contains(r"\+") == False).all()


def test_rows_rank_by_best_member_and_n_counts_rows():
    kif = kif_network()
    table = kif.importance_table(n=2)

    assert list(table["rank"]) == [1, 2]
    assert list(table["score"]) == sorted(table["score"], reverse=True)
    assert len(member_tokens(table)) >= 2
    assert member_tokens(table) == [t for keys in table["interaction"] for t in keys.split(";")]


def test_correlation_column_keeps_the_sign():
    table = kif_network().importance_table()

    forms = row_with(table, ARG_PHOSPHATE_SB)
    breaks = row_with(table, ARG_BASE_HB)
    assert forms["correlation"] > 0
    assert breaks["correlation"] < 0
    assert forms["score"] == pytest.approx(abs(forms["correlation"]), abs=1e-5)  # analyzer rounds r
    assert forms["occupancy"] == pytest.approx(0.5)


def test_categorical_target_gives_occupancy_per_state():
    labels = ["closed"] * 4 + ["open"] * 4
    table = kif_network(labels, "categorical").importance_table()

    assert "correlation" not in table.columns
    row = row_with(table, ARG_PHOSPHATE_SB)
    assert row["occupancy_closed"] == pytest.approx(0.0)
    assert row["occupancy_open"] == pytest.approx(1.0)


def test_importance_to_csv(tmp_path):
    path = tmp_path / "top.csv"
    kif_network().importance_to_csv(path, n=3)

    written = pd.read_csv(path)
    assert len(written) == 3
    assert written.loc[0, "interaction_type"] == "saltbridge+hbond"


def test_visualize_draws_every_member_of_the_top_rows(tmp_path):
    kif = kif_network()
    kif.calculate_importance_scores("correlation")
    top = kif.importance_table(n=1)
    assert top.loc[0, "interaction_type"] == "saltbridge+hbond"

    merged = kif.visualize(str(tmp_path / "merged.pml"), top_n=1)[0].read_text()
    single = kif.visualize(str(tmp_path / "single.pml"), top_n=1, merge_overlapping=False)[0].read_text()

    assert merged.count("key: ") == 2
    assert token(ARG_PHOSPHATE_HB) in merged
    assert single.count("key: ") == 1


def test_scores_without_a_contact_or_nan_are_skipped():
    kif = kif_network()
    scores = dict(kif.calculate_importance_scores("correlation"))
    scores["not-a-contact"] = 1.0
    scores[token(ARG_BASE_HB)] = float("nan")

    table = build_importance_table(kif.contact_result, scores, TARGET, "continuous")
    assert token(ARG_BASE_HB) not in member_tokens(table)
    assert "not-a-contact" not in member_tokens(table)


def test_watcon_importance_table_and_top_n(tmp_path):
    water = Interaction(
        Endpoint.from_residue("SER", 10, chain="A"),
        Endpoint.from_residue("HOH", 500, chain="W", water_info={"water_id": 500}),
        InteractionType.HBOND,
    )
    other_water = Interaction(
        Endpoint.from_residue("ASP", 20, chain="A"),
        Endpoint.from_residue("HOH", 501, chain="W", water_info={"water_id": 501}),
        InteractionType.HBOND,
    )
    scores = pd.DataFrame({
        token(water): [0, 0, 0, 0, 1, 1, 1, 1],
        token(other_water): [1, 1, 1, 1, 1, 1, 0, 0],
    }, dtype=float)
    network = WatConNetwork()
    network.add_result("trajectory", ContactResult([water, other_water], scores))
    network.trajectory_target_values = TARGET
    network.trajectory_target_type = "continuous"
    network.calculate_water_importance_scores(method="correlation")

    table = network.importance_table()
    assert list(table["interaction"]) == [token(water), token(other_water)]
    assert table.loc[1, "correlation"] < 0
    assert table.loc[1, "score"] == pytest.approx(abs(table.loc[1, "correlation"]), abs=1e-5)

    script = network.visualize(str(tmp_path / "water.pml"), top_n=1)[0].read_text()
    assert script.count("key: ") == 1
    assert token(water) in script
