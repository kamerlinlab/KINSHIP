"""Ranked importance tables for KIF and WatCon, with overlapping contacts merged.

KIF (``KIFNetwork``) and WatCon (``WatConNetwork``) score every contact of a
trajectory against a target. ``build_importance_table`` turns those scores
into one table, highest score first, with the residues, parts, and type of
each contact, the direction of its effect, and its occupancy.

Overlapping contacts
--------------------
The detailed contact detectors run independently, so one physical contact can
be reported under more than one type. An Arg guanidinium against a phosphate
is a charge-assisted hydrogen bond: when it is close and well aligned it
passes both the salt-bridge test (charged atoms within 4.5 Å) and the
hydrogen-bond test (donor–acceptor ≤ 3.5 Å, near-linear angle), and appears
as two contacts with nearly the same per-frame scores, correlation, and
occupancy. Ranked separately, the one contact takes two places in the table.

With ``merge_overlapping=True`` (the default), contacts that join the same
two residues through the same parts (``sc-bb``, ``mc-mc``, ...) and are not
van der Waals become one row. The row takes its ``score``, direction columns,
and ``occupancy`` from its highest-scoring member, and lists every member:
``interaction_type`` joins the member types in score order
(``"saltbridge+hbond"``), ``member_scores`` gives each member's score in that
same order (``"0.7981+0.7466"``), and ``interaction`` joins the member keys
with ``";"``. Rows are ranked by their best member, so ``n`` counts rows, not
contacts.

What is never merged:

- **Van der Waals contacts.** ``vdw`` is a per-frame fallback: it is
  recorded for a residue pair only in frames where no other type was found
  for that pair. A vdW contact therefore never coexists with a specific
  contact of the same pair in one frame; it is a different state ("touching,
  with no specific contact"), often with the opposite sign of correlation,
  and stays a row of its own.
- **Contacts through different parts.** An Arg side chain against a
  nucleotide's phosphate (``sc-bb``) and against its base (``sc-bs``) are
  different contacts and stay separate rows.

Contacts are identified by residues, type, and parts, not by atoms: two
hydrogen bonds of one type between the same parts (Arg NH1→OP1 and
NH2→OP2) are already one contact before any merging.

On the fast trajectory path each residue pair has a single type, so nothing
overlaps and merging changes nothing there.

Merging only changes how the table is laid out. Importance scores,
``get_top_interactions()``, and residue importance are per contact as before.
"""

from __future__ import annotations

from typing import Dict, Hashable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from kinship.analysis.classification import split_by_labels
from kinship.core.contact_result import ContactResult
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType


def overlap_group(interaction: Interaction) -> Hashable:
    """Contacts with equal groups are merged into one table row.

    The group is the two endpoints and their parts, so the type is left out.
    A van der Waals contact is its own group (see the module docstring).
    """
    key = interaction.key
    if interaction.interaction_type is InteractionType.VDW:
        return key.to_token()
    return (key.endpoint1, key.part1, key.endpoint2, key.part2)


def build_importance_table(
    result: ContactResult,
    scores: Mapping[str, float],
    target_values: Sequence,
    target_type: Optional[str],
    *,
    n: Optional[int] = None,
    merge_overlapping: bool = True,
) -> pd.DataFrame:
    """The ``n`` highest-scoring contacts (all with ``None``) as a DataFrame.

    Args:
        result: Trajectory contacts with per-frame scores, one per target value.
        scores: Importance score of each contact, keyed by interaction token.
            Rows are ranked by the absolute score, so a signed Pearson r ranks
            contacts that break and contacts that form together.
        target_values: The per-frame target the scores were calculated against.
        target_type: ``"categorical"`` for two states; anything else is
            treated as a continuous target.
        n: Number of rows to keep. With merging, a row can hold several contacts.
        merge_overlapping: Merge specific contacts that join the same residues
            through the same parts into one row (see the module docstring).

    Columns:
        ``rank``; ``res1_name``, ``res1_num``, ``res1_chain``, ``res1_part``
        and the same for ``res2``; ``interaction_type`` (member types joined by
        ``"+"``); ``score`` (best member, absolute); ``member_scores`` (every
        member's absolute score, joined by ``"+"`` in the order of
        ``interaction_type``); then the direction of the effect:
        ``correlation`` for a continuous target, the signed Pearson r between
        the contact's per-frame score and the target (positive: the contact
        forms more as the target grows); or ``occupancy_<state>`` for each of
        the two states of a categorical target, the contact's occupancy in the
        frames of that state; then ``occupancy`` over all frames, and
        ``interaction`` (member keys joined by ``";"``). Direction and
        occupancy columns describe the best member.
    """
    if result.scores is None:
        raise ValueError("An importance table needs a trajectory result with per-frame scores")
    index = result.interaction_index
    ranked = sorted(
        ((token, abs(float(score))) for token, score in scores.items()
         if token in index and not np.isnan(score)),
        key=lambda item: -item[1],
    )
    groups: Dict[Hashable, List[tuple]] = {}
    for token, score in ranked:
        group = overlap_group(index[token]) if merge_overlapping else token
        groups.setdefault(group, []).append((token, score))
    rows = list(groups.values())[:n]

    best = [members[0][0] for members in rows]
    if target_type == "categorical":
        direction = _state_occupancies(result, target_values, best)
    else:
        direction = {"correlation": _signed_correlations(result, target_values, best)}
    occupancies = _occupancies(result)

    first = [index[token].endpoint1 for token in best]
    second = [index[token].endpoint2 for token in best]
    return pd.DataFrame({
        "rank": np.arange(1, len(rows) + 1),
        "res1_name": [end.name for end in first],
        "res1_num": [end.number for end in first],
        "res1_chain": [end.chain for end in first],
        "res1_part": [end.part for end in first],
        "res2_name": [end.name for end in second],
        "res2_num": [end.number for end in second],
        "res2_chain": [end.chain for end in second],
        "res2_part": [end.part for end in second],
        "interaction_type": [
            "+".join(index[token].interaction_type.to_string() for token, _ in members)
            for members in rows
        ],
        "score": [members[0][1] for members in rows],
        "member_scores": ["+".join(f"{score:.4f}" for _, score in members) for members in rows],
        **direction,
        "occupancy": [occupancies[token] for token in best],
        "interaction": [";".join(token for token, _ in members) for members in rows],
    })


def member_tokens(table: pd.DataFrame) -> List[str]:
    """Every contact key in an importance table, merged rows expanded, in rank order."""
    return [token for keys in table["interaction"] for token in keys.split(";")]


def _signed_correlations(result: ContactResult, target_values, tokens: List[str]) -> List[float]:
    """Pearson r of each contact's per-frame score with the target; 0 for a constant contact."""
    frames = result.canonical_scores
    target = np.asarray(target_values, dtype=float)
    values = []
    for token in tokens:
        column = frames[token].to_numpy(dtype=float)
        values.append(0.0 if column.std() == 0 else float(np.corrcoef(column, target)[0, 1]))
    return values


def _occupancies(result: ContactResult) -> Dict[str, float]:
    """Occupancy of each contact over the result's frames, by token.

    Fraction of frames with a score above zero (binary and sigmoid scoring),
    or the mean score (continuous scoring), as ``ContactResult.get_occupancies``.
    """
    return dict(zip(result.canonical_scores.columns, result._occupancy_values()))


def _state_occupancies(result: ContactResult, labels, tokens: List[str]) -> Dict[str, List[float]]:
    """``occupancy_<state>`` columns, states in order of first appearance."""
    columns = {}
    for state, frames in split_by_labels(result, labels).items():
        by_token = _occupancies(frames)
        columns[f"occupancy_{state}"] = [by_token[token] for token in tokens]
    return columns
