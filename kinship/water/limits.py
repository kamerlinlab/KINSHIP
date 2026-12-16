"""Water-count guard and the box the analyzed waters occupy over a trajectory."""

from __future__ import annotations

import numpy as np

from kinship.core.constants import MAX_WATER_MOLECULES


def abort_if_too_many_waters(n_waters: int, *, limit: int = MAX_WATER_MOLECULES) -> None:
    """Stop before distance, density, or hydrogen-bond work on a full solvent box."""
    count = int(n_waters)
    if count <= int(limit):
        return
    raise RuntimeError(
        f"Stopping: {count} waters would be included in the contact calculation "
        f"(limit {int(limit)}). "
        "Pass active_region to restrict the waters, or raise "
        "MAX_WATER_MOLECULES in kinship/core/constants.py."
    )


def water_molecule_count(atomgroup) -> int:
    """Number of distinct water residues in an atom group."""
    if atomgroup is None or len(atomgroup) == 0:
        return 0
    return int(np.unique(atomgroup.resindices).size)


def inspect_water_trajectory(universe, atomgroup, padding: float = 2.0, step: int = 1):
    """One pass: enforce the water-count limit and return the density box.

    The box is the min/max of ``atomgroup`` on every ``step``-th frame, plus
    ``padding`` Å. ``None`` means no water was present on any of them.
    """
    if atomgroup is None:
        return None
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    saw_atoms = False
    for _ in universe.trajectory[::step]:
        abort_if_too_many_waters(water_molecule_count(atomgroup))
        if len(atomgroup) == 0:
            continue
        positions = np.asarray(atomgroup.positions, dtype=float)
        lo = np.minimum(lo, positions.min(axis=0))
        hi = np.maximum(hi, positions.max(axis=0))
        saw_atoms = True
    if len(universe.trajectory):
        universe.trajectory[0]
    if not saw_atoms:
        return None
    lo = lo - padding
    hi = hi + padding
    span = hi - lo
    center = (lo + hi) / 2.0
    return center, float(span[0]), float(span[1]), float(span[2])
