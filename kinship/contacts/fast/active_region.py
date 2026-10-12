"""Limit trajectory contacts to a WatCon-style active region and cap the water count."""

from __future__ import annotations

import numpy as np

from kinship.contacts.constants import MAX_WATER_MOLECULES


def active_region_selections(
    universe,
    reference: str,
    radius: float,
    *,
    use_com: bool,
    water_names,
) -> tuple[str, str, str]:
    """Return solute, water, and hydrogen-bond selections around a reference.

    Matches WatCon ``select_active_region``: reference residues are kept, and
    every other protein atom or water within ``radius`` of the reference
    (or of its center of mass) is kept. The center of mass is taken from the
    current frame.

    The reference itself is kept even when it is a ligand rather than protein,
    so water–ligand contacts can be clustered onto ``WCL`` sites. Waters are
    never part of the solute selection.
    """
    ref = universe.select_atoms(reference)
    if len(ref) == 0:
        raise ValueError(f"active_region matched no atoms: {reference}")
    if use_com:
        x, y, z = ref.center_of_mass()
        zone = f"sphzone {float(radius)} point {x} {y} {z}"
    else:
        zone = f"sphzone {float(radius)} ({reference})"
    resids = " ".join(str(int(resid)) for resid in sorted({int(resid) for resid in ref.resids}))
    waters = " ".join(str(name) for name in water_names)
    solute = (
        f"((protein and not name H* and ({zone})) or "
        f"(resid {resids} and not name H* and not resname {waters}))"
    )
    water = f"resname {waters} and not name H* and ({zone})"
    hbonds = f"({solute}) or (resname {waters} and ({zone}))"
    return solute, water, hbonds


def resid_window_selection(first_res: int, last_res: int, extra_resids=()) -> str:
    """Residue window for solute atoms, plus reference residues outside that window.

    Protein contacts stay inside ``first_res``–``last_res`` (the CA range).
    A ligand whose residue number sits past the last protein residue is still
    included, otherwise its waters cannot be clustered.
    """
    window = f"resid {int(first_res)}-{int(last_res)}"
    extras = sorted(
        {
            int(resid)
            for resid in extra_resids
            if int(resid) < int(first_res) or int(resid) > int(last_res)
        }
    )
    if not extras:
        return window
    return f"({window} or resid {' '.join(str(resid) for resid in extras)})"


def solute_heavy_selection(
    protein_selection: str | None,
    first_res: int,
    last_res: int,
    reference_resids=(),
) -> str:
    """Heavy-atom selection for trajectory scoring, including an out-of-range ligand."""
    window = resid_window_selection(first_res, last_res, reference_resids)
    if protein_selection:
        return f"({protein_selection}) and ({window})"
    return f"not name H* and ({window})"


def abort_if_too_many_waters(n_waters: int, *, limit: int = MAX_WATER_MOLECULES) -> None:
    """Stop before distance, density, or hydrogen-bond work on a full solvent box."""
    count = int(n_waters)
    if count <= int(limit):
        return
    raise RuntimeError(
        f"Stopping: {count} waters would be included in the contact calculation "
        f"(limit {int(limit)}). An 8 Å water sphere stays under this limit. "
        "Pass active_region to restrict the waters, or raise "
        "MAX_WATER_MOLECULES in kinship/contacts/constants.py."
    )


def water_molecule_count(atomgroup) -> int:
    """Number of distinct water residues in an atom group."""
    if atomgroup is None or len(atomgroup) == 0:
        return 0
    return int(np.unique(atomgroup.resindices).size)


def inspect_water_trajectory(universe, atomgroup, padding: float = 2.0):
    """One pass: enforce the water-count limit and return the density box.

    The box is the min/max of ``atomgroup`` on every frame, plus ``padding`` Å.
    ``None`` means no water was present on any frame.
    """
    if atomgroup is None:
        return None
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    saw_atoms = False
    for _ in universe.trajectory:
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


def abort_if_water_group_too_large(universe, atomgroup) -> None:
    """Abort if any frame of an updating water group exceeds the water limit."""
    inspect_water_trajectory(universe, atomgroup)
