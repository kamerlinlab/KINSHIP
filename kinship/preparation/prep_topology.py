"""Assign PDB chainIDs and write a reloadable prepped topology (PDB or PQR)."""

from collections import defaultdict
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase

from MDAnalysis import Universe

_CHAIN_LETTERS = ascii_uppercase + ascii_lowercase
_PLACEHOLDER_CHAIN_IDS = {"", "SYSTEM", "SYST"}


def is_missing_chain_id(value: str) -> bool:
    """True when a chain field is blank or an MDAnalysis placeholder (not a PDB chain)."""
    return str(value or "").strip().upper() in _PLACEHOLDER_CHAIN_IDS


def chain_id_of_atom(atom) -> str:
    """PDB ``chainID`` only. Segid is never used; SYSTEM/blank count as missing."""
    value = str(getattr(atom, "chainID", "") or "").strip()
    return "" if is_missing_chain_id(value) else value


def needs_chain_assignment(universe: Universe) -> bool:
    """Return True when protein atoms have no usable PDB chainIDs.

    Ligand/water chain letters are ignored so a blank-chain protein is still
    assigned A/B/... even if solvent already has a chainID.
    """
    if len(universe.atoms) == 0:
        return False
    topology = getattr(universe, "_topology", None)
    if topology is None or not hasattr(topology, "chainIDs"):
        return True
    protein = universe.select_atoms("protein")
    atoms = protein.atoms if len(protein) else universe.atoms
    return all(not chain_id_of_atom(atom) for atom in atoms)


def assign_chain_ids(universe: Universe) -> Universe:
    """
    Assign chainIDs when none are present.

    Unique residue numbers share chain A. Each later copy of the same residue
    number is assigned the next letter (B, C, ...).
    """
    if not hasattr(getattr(universe, "_topology", None), "chainIDs"):
        universe.add_TopologyAttr("chainIDs", ["A"] * universe.atoms.n_atoms)

    seen_counts: dict[int, int] = defaultdict(int)
    for residue in universe.residues:
        resnum = int(residue.resid)
        occurrence = seen_counts[resnum]
        if occurrence >= len(_CHAIN_LETTERS):
            raise ValueError(
                f"Residue {resnum} occurs more than {len(_CHAIN_LETTERS)} times; "
                "cannot assign a unique PDB chain letter."
            )
        letter = _CHAIN_LETTERS[occurrence]
        seen_counts[resnum] = occurrence + 1
        residue.atoms.chainIDs = [letter] * len(residue.atoms)
    return universe


def universe_has_charges(universe: Universe) -> bool:
    """True when this Universe exposes per-atom charges (e.g. prmtop, PQR)."""
    return hasattr(universe.atoms, "charges")


def _ensure_pqr_radii(universe: Universe) -> None:
    """PQR writers need radii; guess van der Waals values when they are missing."""
    if hasattr(universe.atoms, "radii"):
        return
    from MDAnalysis.topology.tables import vdwradii

    radii = []
    for atom in universe.atoms:
        element = str(getattr(atom, "element", "") or "").strip().upper()
        if not element:
            element = str(atom.type or atom.name or "C")[0].upper()
        radii.append(float(vdwradii.get(element, vdwradii.get(element[:1], 1.5))))
    universe.add_TopologyAttr("radii", radii)


def _write_prepped_frame0(universe: Universe, path: str | Path) -> str:
    output = str(path)
    frame = universe.trajectory.frame
    universe.trajectory[0]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    universe.atoms.write(output)
    universe.trajectory[frame]
    return output


def write_prepped_pdb(universe: Universe, path: str | Path) -> str:
    """Write the current topology (frame 0 coordinates) as a PDB with assigned chains."""
    return _write_prepped_frame0(universe, path)


def write_prepped_pqr(universe: Universe, path: str | Path) -> str:
    """Write frame 0 as PQR so chainIDs and charges both survive a reload."""
    if not universe_has_charges(universe):
        raise ValueError("Cannot write PQR without per-atom charges")
    _ensure_pqr_radii(universe)
    return _write_prepped_frame0(universe, path)


def prepped_pdb_path(source_file: str) -> str:
    source = Path(source_file)
    return str(source.with_name(f"{source.stem}_prepped.pdb"))


def prepped_pqr_path(source_file: str) -> str:
    source = Path(source_file)
    return str(source.with_name(f"{source.stem}_prepped.pqr"))
