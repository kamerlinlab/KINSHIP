"""Convert ContactResult objects to KIN, KIF, and WatCon networks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

from kinship.contacts.detectors.base import Interaction

if TYPE_CHECKING:
    from kinship.contacts.contact_analyzer import ContactResult
    from kinship.kin.kin_network import KINNetwork
    from kinship.kif.kif_network import KIFNetwork
    from kinship.watcon.watcon_network import WatConNetwork


def _copy_interaction(interaction: Interaction, occupancy: float) -> Interaction:
    """Copy an interaction with an explicit occupancy and default chain IDs."""
    return replace(
        interaction,
        occupancy=occupancy,
        chain1=interaction.chain1 or "A",
        chain2=interaction.chain2 or "A",
        metadata=dict(interaction.metadata or {}),
    )


def _default_name(contact_result: "ContactResult", fallback: str) -> str:
    """Name a network after its source file, or fall back if there isn't one."""
    if contact_result.source_file:
        return Path(contact_result.source_file).stem
    return fallback


def _occupancy_for(
    occupancies: dict,
    contact_result: "ContactResult",
    interaction: Interaction,
    idx: int,
) -> float:
    occupancy = occupancies.get(interaction.to_string())
    if occupancy is None and contact_result.scores is not None and idx < len(contact_result.scores.columns):
        occupancy = occupancies.get(contact_result.scores.columns[idx], 1.0)
    return 1.0 if occupancy is None else occupancy


def _interactions_with_occupancy(contact_result: "ContactResult") -> list[Interaction]:
    occupancies = contact_result.get_occupancies()
    return [
        _copy_interaction(interaction, _occupancy_for(occupancies, contact_result, interaction, idx))
        for idx, interaction in enumerate(contact_result.interactions)
    ]


def _apply_metadata(network, contact_result: "ContactResult", *, include_n_frames: bool = True) -> None:
    network.metadata["source_file"] = contact_result.source_file
    network.metadata["scoring_type"] = contact_result.scoring_type
    if include_n_frames:
        network.metadata["n_frames"] = contact_result.n_frames


def to_kin_network(contact_result: "ContactResult", name: Optional[str] = None) -> "KINNetwork":
    """Convert a ContactResult to a KINNetwork."""
    from kinship.kin.kin_network import KINNetwork

    network = KINNetwork(name=name or _default_name(contact_result, "ContactNetwork"))
    network.add_interactions(_interactions_with_occupancy(contact_result))
    _apply_metadata(network, contact_result)
    return network


def to_watcon_network(contact_result: "ContactResult", name: Optional[str] = None) -> "WatConNetwork":
    """Convert a ContactResult to a WatConNetwork."""
    from kinship.watcon.watcon_network import WatConNetwork

    network = WatConNetwork(name=name or _default_name(contact_result, "ContactNetwork"))
    network.add_interactions(_interactions_with_occupancy(contact_result))
    _apply_metadata(network, contact_result)
    return network


def to_kif_network(
    contact_result: "ContactResult",
    target_values: Optional[np.ndarray] = None,
    name: Optional[str] = None,
) -> "KIFNetwork":
    """Convert a ContactResult to a KIFNetwork for conformational analysis."""
    from kinship.kif.kif_network import KIFNetwork

    kif = KIFNetwork(name=name or _default_name(contact_result, "KIFNetwork"))
    scores = contact_result.scores

    if scores is not None and len(scores) > 0:
        n_cols = len(scores.columns)
        for frame_idx in range(len(scores)):
            frame_interactions = [
                _copy_interaction(interaction, occupancy=1.0)
                for idx, interaction in enumerate(contact_result.interactions)
                if idx < n_cols and scores.iloc[frame_idx, idx] > 0
            ]
            target = target_values[frame_idx] if target_values is not None else 0.0
            kif.add_frame_interactions(frame_interactions, target)
    elif target_values is not None and scores is None:
        frame_interactions = [
            _copy_interaction(interaction, occupancy=1.0)
            for interaction in contact_result.interactions
        ]
        kif.add_frame_interactions(frame_interactions, target_values[0])
    else:
        kif.add_interactions(_interactions_with_occupancy(contact_result))

    if target_values is not None:
        kif.target_values = np.array(target_values)

    _apply_metadata(kif, contact_result, include_n_frames=False)
    return kif