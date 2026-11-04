"""Which molecules a contact analysis includes.

The macromolecule (protein and nucleic acid) is always analyzed. Ligands are
analyzed only when named with ``ligands=``. Waters are analyzed when
``include_waters`` is set, and only those within the water shell of the
macromolecule and named ligands. Ions, cofactors, and any other residue that
is none of these are left out.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Collection, Optional

import numpy as np

from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.core.endpoints import MoleculeKind

# Residues listed in one warning before the rest are counted.
_MAX_LISTED = 10


def macromolecule_selection() -> str:
    """Protein and nucleic-acid residues, by MDAnalysis keyword or registry name.

    Read from the registry on every call, so custom residue names registered
    in ``DEFAULT_CHEMISTRY`` are included.
    """
    names = sorted(
        name
        for name, chemistry in DEFAULT_CHEMISTRY.entries.items()
        if chemistry.kind in (MoleculeKind.PROTEIN, MoleculeKind.NUCLEIC_ACID)
    )
    return f"(protein or nucleic or resname {' '.join(names)})"


def nucleic_selection() -> str:
    names = sorted(
        name
        for name, chemistry in DEFAULT_CHEMISTRY.entries.items()
        if chemistry.kind == MoleculeKind.NUCLEIC_ACID
    )
    return f"(nucleic or resname {' '.join(names)})"


def solute_selection(ligand_selection: Optional[str] = None) -> str:
    """The macromolecule plus the named ligands."""
    macromolecule = macromolecule_selection()
    if not ligand_selection:
        return macromolecule
    return f"({macromolecule} or {ligand_selection})"


def water_shell_selection(
    radius: Optional[float],
    ligand_selection: Optional[str] = None,
) -> Optional[str]:
    """Atoms within ``radius`` Å of any macromolecule or named-ligand atom, or None for no limit."""
    if radius is None:
        return None
    return f"around {float(radius)} {solute_selection(ligand_selection)}"


@dataclass(frozen=True)
class LigandSpec:
    """Ligands named for one analysis.

    ``ligands`` accepts residue names (``["ATP", "MG2"]``), a dict from residue
    name to the label used to compare ligands across structures
    (``{"ATP": "LIG", "ANP": "LIG"}``), or an MDAnalysis selection string
    (``"resname ATP and resid 401"``). A single residue name must be given as
    a list, since a bare string is read as a selection.
    """

    selection: Optional[str] = None
    labels: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def parse(cls, ligands) -> "LigandSpec":
        if ligands is None:
            return cls()
        if isinstance(ligands, LigandSpec):
            return ligands
        if isinstance(ligands, str):
            return cls(selection=ligands) if ligands.strip() else cls()
        if isinstance(ligands, Mapping):
            labels = {str(name): str(label) for name, label in ligands.items()}
            names = list(labels)
        else:
            labels = {}
            names = [str(name) for name in ligands]
        if not names:
            return cls()
        return cls(selection=f"resname {' '.join(names)}", labels=labels)

    @property
    def clause(self) -> Optional[str]:
        """Selection of every atom of each named ligand residue."""
        if self.selection is None:
            return None
        return f"(byres ({self.selection}))"


def residue_label(residue) -> str:
    """``NAME-NUM-CHAIN`` for an MDAnalysis residue."""
    atom = residue.atoms[0]
    chain = str(getattr(atom, "chainID", "") or getattr(atom, "segid", "") or "")
    return f"{residue.resname}-{int(residue.resid)}-{chain}"


def _listed(residues) -> str:
    labels = [residue_label(residue) for residue in residues]
    shown = ", ".join(labels[:_MAX_LISTED])
    if len(labels) > _MAX_LISTED:
        shown += f", and {len(labels) - _MAX_LISTED} more"
    return shown


def _water_clause(water_names: Collection[str]) -> str:
    return f"resname {' '.join(sorted(set(water_names)))}"


def ligand_residues(universe, spec: LigandSpec, water_names: Collection[str]):
    """Residues named by ``spec``, checked against the macromolecule and waters."""
    if spec.selection is None:
        return universe.residues[[]]
    try:
        atoms = universe.select_atoms(spec.clause)
    except Exception as exc:
        raise ValueError(
            f"ligands={spec.selection!r} is not a valid MDAnalysis selection ({exc}). "
            "Pass residue names as a list, for example ligands=['ATP']."
        ) from exc
    if len(atoms) == 0:
        raise ValueError(f"ligands matched no atoms: {spec.selection}")
    residues = atoms.residues
    overlap = residues.atoms.select_atoms(
        f"{macromolecule_selection()} or {_water_clause(water_names)}"
    ).residues
    if len(overlap):
        raise ValueError(
            "ligands must not select protein, nucleic-acid, or water residues; "
            f"it matched {_listed(overlap)}"
        )
    return residues


def warn_left_out_residues(universe, ligands, water_names: Collection[str]) -> None:
    """Warn about multi-atom residues that are analyzed only when named as ligands."""
    kept = universe.select_atoms(
        f"{macromolecule_selection()} or {_water_clause(water_names)}"
    ).residues.resindices
    known = np.union1d(kept, ligands.resindices)
    left_out = [
        residue
        for residue in universe.residues[~np.isin(universe.residues.resindices, known)]
        if len(residue.atoms) > 1
    ]
    if left_out:
        warnings.warn(
            "Left out of contact analysis (not protein, nucleic acid, water, or a "
            f"named ligand): {_listed(left_out)}. Pass ligands=[...] to include them.",
            UserWarning,
            stacklevel=3,
        )


def warn_ligands_with_nucleic_acid(universe, ligands) -> None:
    if len(ligands) == 0 or len(universe.select_atoms(nucleic_selection())) == 0:
        return
    warnings.warn(
        "Ligand–nucleobase stacking is not detected yet; those contacts are "
        "reported as other interaction types.",
        UserWarning,
        stacklevel=3,
    )


def check_fast_ligand_numbering(universe, ligands) -> None:
    """Fast analysis keys residues by number, so a ligand must not share one."""
    if len(ligands) == 0:
        return
    numbers = set(universe.select_atoms(macromolecule_selection()).resids.tolist())
    shared = [residue for residue in ligands if int(residue.resid) in numbers]
    if shared:
        raise ValueError(
            "Fast trajectory analysis identifies residues by number, and these "
            f"ligands share a number with a protein or nucleic-acid residue: {_listed(shared)}. "
            "Renumber the ligands or use fast=False."
        )
