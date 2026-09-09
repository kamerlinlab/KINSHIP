"""Convert ContactResult objects to KIN, KIF, and WatCon networks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from kinship.contacts.contact_result import ContactResult
    from kinship.kin.kin_network import KINNetwork
    from kinship.kif.kif_network import KIFNetwork
    from kinship.watcon.watcon_network import WatConNetwork

def _default_name(contact_result: "ContactResult", fallback: str) -> str:
    """Name a network after its source file, or fall back if there isn't one."""
    if contact_result.source_file:
        return Path(contact_result.source_file).stem
    return fallback


def _apply_derived_occupancies(contact_result: "ContactResult") -> None:
    """Project observation occupancies onto canonical interaction records."""
    occupancies = contact_result.get_occupancies()
    columns = (
        list(contact_result.scores.columns)
        if contact_result.scores is not None
        else []
    )
    for index, interaction in enumerate(contact_result.interactions):
        value = occupancies.get(interaction.to_string())
        if value is None and index < len(columns):
            value = occupancies.get(columns[index])
        if value is not None:
            interaction.occupancy = float(value)

def _apply_metadata(network, contact_result: "ContactResult", *, include_n_frames: bool = True) -> None:
    network.metadata["source_file"] = contact_result.source_file
    network.metadata["scoring_type"] = contact_result.scoring_type
    if include_n_frames:
        network.metadata["n_frames"] = contact_result.n_frames


def to_kin_network(contact_result: "ContactResult", name: Optional[str] = None) -> "KINNetwork":
    """Convert a ContactResult to a KINNetwork."""
    from kinship.kin.kin_network import KINNetwork

    network_name = name or _default_name(contact_result, "ContactNetwork")
    _apply_derived_occupancies(contact_result)
    network = KINNetwork(name=network_name)
    network.add_result(network_name, contact_result)
    _apply_metadata(network, contact_result)
    return network


def to_watcon_network(contact_result: "ContactResult", name: Optional[str] = None) -> "WatConNetwork":
    """Convert a ContactResult to a WatConNetwork."""
    from kinship.watcon.watcon_network import WatConNetwork

    network_name = name or _default_name(contact_result, "ContactNetwork")
    _apply_derived_occupancies(contact_result)
    network = WatConNetwork(name=network_name)
    network.add_structure(
        network_name,
        contact_result=contact_result,
        water_mode=contact_result.metadata.get("water_mode") or "individual",
    )
    _apply_metadata(network, contact_result)
    return network


def to_kif_network(
    contact_result: "ContactResult",
    target_values: Optional[np.ndarray] = None,
    name: Optional[str] = None,
) -> "KIFNetwork":
    """Convert a ContactResult to a KIFNetwork for conformational analysis."""
    from kinship.kif.kif_network import KIFNetwork

    _apply_derived_occupancies(contact_result)
    kif = KIFNetwork(name=name or _default_name(contact_result, "KIFNetwork"))
    kif.add_result("trajectory", contact_result)
    if target_values is not None:
        kif.target_values = np.array(target_values)
        kif.target_type = "continuous"

    _apply_metadata(kif, contact_result, include_n_frames=False)
    return kif