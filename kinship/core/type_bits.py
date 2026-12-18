"""Per-frame interaction types of a contact as bits, and the label drawn from them.

A contact result keeps one row per contact and, in the ``"types"`` score
channel, one integer per frame: the OR of ``TYPE_BITS`` for every type
detected on that frame, 0 when the contact is absent. ``VDW`` is set only on
frames with no more specific type, so it means "in contact, nothing more".

A frame counts once, for its top type in ``TYPE_PRIORITY``. A contact's label
is the type that tops the most of its frames; ties go to the higher priority.
With ``ignore_vdw`` the label is the most common specific type whenever the
contact has one, and ``VDW`` only when it has nothing else.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from kinship.core.interaction_types import InteractionType

TYPES_CHANNEL = "types"

# Highest priority first, as the detailed detectors are tried.
TYPE_PRIORITY = (
    InteractionType.BASE_PAIR,
    InteractionType.BASE_STACKING,
    InteractionType.SALT_BRIDGE,
    InteractionType.HBOND,
    InteractionType.METAL,
    InteractionType.HALOGEN_BOND,
    InteractionType.CATION_PI,
    InteractionType.PI_PI,
    InteractionType.HYDROPHOBIC,
    InteractionType.VDW,
)
TYPE_BITS: Dict[InteractionType, int] = {kind: 1 << index for index, kind in enumerate(TYPE_PRIORITY)}
VDW_BIT = TYPE_BITS[InteractionType.VDW]
SPECIFIC_BITS = sum(TYPE_BITS.values()) - VDW_BIT
TYPE_DTYPE = np.int32


def decode_type_bits(value: int) -> List[InteractionType]:
    """Types set in one frame's bits, highest priority first."""
    value = int(value)
    return [kind for kind in TYPE_PRIORITY if value & TYPE_BITS[kind]]


def with_vdw_fallback(bits: np.ndarray, present: np.ndarray) -> np.ndarray:
    """``bits`` with VDW on each present frame that has no specific type, and only there."""
    bits = np.asarray(bits, dtype=TYPE_DTYPE) & SPECIFIC_BITS
    bits[np.asarray(present, dtype=bool) & (bits == 0)] = VDW_BIT
    return bits


def top_type_index(bits: np.ndarray) -> np.ndarray:
    """Index in ``TYPE_PRIORITY`` of each frame's top type; -1 where no type is set."""
    bits = np.asarray(bits, dtype=np.int64)
    # The lowest set bit is the highest-priority type.
    lowest = bits & -bits
    index = np.full(bits.shape, -1, dtype=np.int64)
    set_ = lowest > 0
    index[set_] = np.log2(lowest[set_]).astype(np.int64)
    return index


def top_type_counts(bits: np.ndarray) -> np.ndarray:
    """Frames topped by each type, in ``TYPE_PRIORITY`` order."""
    index = top_type_index(bits)
    return np.bincount(index[index >= 0], minlength=len(TYPE_PRIORITY))


def summary_type(bits: np.ndarray, ignore_vdw: bool = False) -> Optional[InteractionType]:
    """The type that tops the most frames, or None when no frame has a type."""
    counts = top_type_counts(bits)
    if ignore_vdw and counts[:-1].any():
        counts = counts.copy()
        counts[-1] = 0
    if not counts.any():
        return None
    # argmax returns the first maximum: the higher priority wins a tie.
    return TYPE_PRIORITY[int(np.argmax(counts))]


def type_fractions(bits: np.ndarray, count: str = "top") -> Dict[InteractionType, float]:
    """Fraction of the contact's frames for each type.

    ``count="top"`` counts each frame once, for its top type, so the
    fractions add up to 1. ``count="any"`` counts every type set on a frame.
    """
    bits = np.asarray(bits, dtype=np.int64)
    present = bits != 0
    n_present = int(present.sum())
    if n_present == 0:
        return {kind: 0.0 for kind in TYPE_PRIORITY}
    if count == "top":
        counts = top_type_counts(bits)
    elif count == "any":
        counts = np.array([int(((bits & TYPE_BITS[kind]) != 0).sum()) for kind in TYPE_PRIORITY])
    else:
        raise ValueError(f"count must be 'top' or 'any', got {count!r}")
    return {kind: float(counts[index]) / n_present for index, kind in enumerate(TYPE_PRIORITY)}
