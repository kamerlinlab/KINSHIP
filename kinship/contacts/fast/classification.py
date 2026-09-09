"""Fast protein-contact classification kept separate from orchestration."""

from typing import Mapping, Set, Tuple

from kinship.contacts.constants import (
    HYDROPHOBIC_RESIDUES,
    NEGATIVE_SB_RESIDUES,
    POSITIVE_SB_RESIDUES,
)
from kinship.contacts.interaction_types import InteractionType


def classify_fast_pair(
    res1_id: int,
    res2_id: int,
    res1_name: str,
    res2_name: str,
    hbond_pairs: Set[Tuple[int, int]] | Mapping[Tuple[int, int], object],
) -> InteractionType:
    first = res1_name.upper()
    second = res2_name.upper()
    if ((first in POSITIVE_SB_RESIDUES and second in NEGATIVE_SB_RESIDUES)
            or (first in NEGATIVE_SB_RESIDUES and second in POSITIVE_SB_RESIDUES)):
        return InteractionType.SALT_BRIDGE
    if tuple(sorted((res1_id, res2_id))) in hbond_pairs:
        return InteractionType.HBOND
    if first in HYDROPHOBIC_RESIDUES and second in HYDROPHOBIC_RESIDUES:
        return InteractionType.HYDROPHOBIC
    return InteractionType.VDW
