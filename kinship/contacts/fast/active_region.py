"""Limit trajectory waters to a WatCon-style active region and cap the water count."""

from __future__ import annotations

import warnings

from kinship.contacts.selections import macromolecule_selection, solute_selection


def active_region_selections(
    universe,
    reference: str,
    radius: float,
    *,
    use_com: bool,
    water_names,
    ligand_selection: str | None = None,
) -> tuple[str, str]:
    """Return water and hydrogen-bond selections for an active region.

    The region limits waters only, as in WatCon ``select_active_region``:
    waters within ``radius`` of the reference (or of its center of mass,
    taken from the current frame) are analyzed. The solute (protein, nucleic
    acid, and the ligands in ``ligand_selection``) is analyzed everywhere, so
    its contacts with each other are not limited. The hydrogen-bond selection
    is that solute plus the region's waters.

    A ligand used as the reference has contacts only when it is also named in
    ``ligand_selection``; otherwise a warning says its contacts are left out.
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
    water = f"resname {waters} and not name H* and ({zone})"
    hbonds = f"({solute_atoms}) or (resname {waters} and ({zone}))"
    return water, hbonds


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
    first_res: int,
    last_res: int,
    ligand_selection: str | None = None,
) -> str:
    """Heavy atoms scored in fast trajectory analysis.

    Protein and nucleic-acid residues in ``first_res``–``last_res``, and every
    named ligand wherever it is numbered. An active region does not limit them.
    """
    solute = (
        f"({macromolecule_selection()} and resid {int(first_res)}:{int(last_res)})"
    )
    if ligand_selection:
        solute = f"({solute} or {ligand_selection})"
    return f"not name H* and {solute}"
