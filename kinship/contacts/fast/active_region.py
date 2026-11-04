"""Limit trajectory contacts to a WatCon-style active region and cap the water count."""

from __future__ import annotations

import warnings

import numpy as np

from kinship.contacts.constants import MAX_WATER_MOLECULES
from kinship.contacts.selections import macromolecule_selection, solute_selection


def active_region_selections(
    universe,
    reference: str,
    radius: float,
    *,
    use_com: bool,
    water_names,
    ligand_selection: str | None = None,
) -> tuple[str, str, str]:
    """Return solute, water, and hydrogen-bond selections around a reference.

    Matches WatCon ``select_active_region``: reference residues are kept, and
    every other solute atom or water within ``radius`` of the reference
    (or of its center of mass) is kept. The center of mass is taken from the
    current frame.

    The solute is protein, nucleic acid, and the ligands in
    ``ligand_selection``. A ligand used as the reference is kept only when it
    is also named there; otherwise a warning says its contacts are left out.
    Waters are never part of the solute selection.
    """
    ref = universe.select_atoms(reference)
    if len(ref) == 0:
        raise ValueError(f"active_region matched no atoms: {reference}")
    if use_com:
        x, y, z = ref.center_of_mass()
        zone = f"sphzone {float(radius)} point {x} {y} {z}"
    else:
        zone = f"sphzone {float(radius)} ({reference})"
    waters = " ".join(str(name) for name in water_names)
    solute_atoms = solute_selection(ligand_selection)
    _warn_unnamed_reference(ref, solute_atoms, waters)
    solute = (
        f"({solute_atoms} and not name H* and (({zone}) or (byres ({reference}))))"
    )
    water = f"resname {waters} and not name H* and ({zone})"
    hbonds = f"({solute}) or (resname {waters} and ({zone}))"
    return solute, water, hbonds


def _warn_unnamed_reference(reference_atoms, solute_atoms: str, waters: str) -> None:
    outside = reference_atoms.residues.atoms.select_atoms(
        f"not {solute_atoms} and not resname {waters}"
    ).residues
    if len(outside) == 0:
        return
    from kinship.contacts.selections import residue_label

    labels = ", ".join(residue_label(residue) for residue in outside)
    warnings.warn(
        f"active_region reference includes {labels}, which is not protein, nucleic "
        "acid, or a named ligand; its own contacts are left out. Add it to "
        "ligands=[...] to include them.",
        UserWarning,
        stacklevel=3,
    )


def solute_heavy_selection(
    region: str | None,
    first_res: int,
    last_res: int,
    ligand_selection: str | None = None,
) -> str:
    """Heavy atoms scored in fast trajectory analysis.

    Protein and nucleic-acid residues in ``first_res``–``last_res``, and every
    named ligand wherever it is numbered. ``region`` limits both to an active
    region.
    """
    solute = (
        f"({macromolecule_selection()} and resid {int(first_res)}:{int(last_res)})"
    )
    if ligand_selection:
        solute = f"({solute} or {ligand_selection})"
    selection = f"not name H* and {solute}"
    if region:
        return f"({region}) and {selection}"
    return selection


def abort_if_too_many_waters(n_waters: int, *, limit: int = MAX_WATER_MOLECULES) -> None:
    """Stop before distance, density, or hydrogen-bond work on a full solvent box."""
    count = int(n_waters)
    if count <= int(limit):
        return
    raise RuntimeError(
        f"Stopping: {count} waters would be included in the contact calculation "
        f"(limit {int(limit)}). "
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
