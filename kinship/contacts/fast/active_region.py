"""Limit trajectory contacts to a WatCon-style active region and refuse huge matrices."""

from __future__ import annotations

import os

import numpy as np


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
        raise ValueError(f"active_region_reference matched no atoms: {reference}")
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


# Bulk water is about 0.033 molecules per Å³, so an 8 Å sphere holds ~70 waters.
# sphzone 8 Å around a ligand is a few hundred. A whole-protein shell or a
# solvent box is tens of thousands and is what exhausts memory in the distance
# matrix, the hydrogen-bond table, and the per-frame coordinate lists.
MAX_WATER_MOLECULES = 4000


def abort_if_too_many_waters(n_waters: int, *, limit: int = MAX_WATER_MOLECULES) -> None:
    """Stop before contact, density, or hydrogen-bond work on a huge water set.

    An 8 Å sphere stays far under ``limit``. A full solvent box does not.
    """
    count = int(n_waters)
    if count <= int(limit):
        return
    raise RuntimeError(
        f"Stopping: {count} waters would be included in the contact calculation "
        f"(limit {int(limit)}). An 8 Å water sphere stays under this limit. "
        "Pass active_region_reference to restrict the waters."
    )


def water_molecule_count(atomgroup) -> int:
    """Number of distinct water residues in an atom group."""
    if atomgroup is None or len(atomgroup) == 0:
        return 0
    return len({int(resid) for resid in atomgroup.resids})


def abort_if_water_group_too_large(universe, atomgroup) -> None:
    """Abort if any frame of an updating water group exceeds the water limit."""
    if atomgroup is None:
        return
    for _ in universe.trajectory:
        abort_if_too_many_waters(water_molecule_count(atomgroup))
    if len(universe.trajectory):
        universe.trajectory[0]


def pairwise_matrix_exceeds_memory(n_atoms: int, n_jobs: int = 1, available: int | None = None) -> bool:
    """True when one float64 distance matrix per worker would use most free RAM."""
    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    needed = int(n_atoms) * int(n_atoms) * 8 * max(1, int(workers))
    if available is None:
        try:
            available = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            return False
    return needed > 0.5 * int(available)


def abort_if_pairwise_matrix_too_large(
    n_atoms: int,
    n_jobs: int = 1,
    available: int | None = None,
) -> None:
    """Stop before allocating a distance matrix that would exhaust RAM.

    Raise rather than SIGKILL. A killed worker leaves the process pool waiting
    on semaphores that no longer exist.
    """
    if n_atoms <= 0 or not pairwise_matrix_exceeds_memory(
        n_atoms, n_jobs=n_jobs, available=available
    ):
        return
    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    needed = n_atoms * n_atoms * 8 * max(1, workers)
    raise RuntimeError(
        f"Stopping before allocating a {n_atoms}x{n_atoms} distance matrix "
        f"({needed / 1e9:.1f} GB across {max(1, workers)} workers). "
        "Pass active_region_reference to limit the system."
    )
