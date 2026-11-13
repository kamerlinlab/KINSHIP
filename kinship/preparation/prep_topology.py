"""Assign PDB chainIDs and write a reloadable prepped topology (PDB or PQR)."""

from collections import defaultdict
from functools import lru_cache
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
    from kinship.contacts.selections import protein_selection

    protein = universe.select_atoms(protein_selection())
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


def labelled_universe(topology, trajectory=None) -> Universe:
    """Universe with chain IDs, assigned as contact analysis assigns them when missing."""
    universe = Universe(str(topology), trajectory) if trajectory is not None else Universe(str(topology))
    if needs_chain_assignment(universe):
        assign_chain_ids(universe)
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


def _pqr_atom_line(atom, serial: int) -> str:
    """Whitespace PQR record with the same chain letter a PDB writer would use.

    MDAnalysis ``PQRWriter`` reads ``chainids`` (not ``chainIDs``) and otherwise
    falls back to segid. Assigned chains live on ``chainIDs`` while segid stays
    ``SYSTEM``, so that writer emits a blank chain column.
    """
    name = str(atom.name or "X")
    if len(name) < 4:
        name = " " + name
    chain = (chain_id_of_atom(atom) or " ")[:1]
    # Fields are whitespace separated, so 4-letter names (ASPH, HISE, TIP4) are kept whole.
    resname = str(atom.resname or "UNK")
    record = str(getattr(atom, "record_type", "ATOM") or "ATOM")
    if record not in {"ATOM", "HETATM"}:
        record = "ATOM"
    pos = atom.position
    # Whitespace-separated fields. A fixed-width chain+resid column glues
    # "A" and "1000" into "A1000", which the PQR parser cannot unpack.
    return (
        f"{record:<4} {serial:6d} {name:<4}  {resname:<3} {chain}"
        f" {int(atom.resid):4d}   {pos[0]:-8.3f} {pos[1]:-8.3f}"
        f" {pos[2]:-8.3f} {float(atom.charge):-7.4f} {float(atom.radius):6.4f}\n"
    )


def write_prepped_pqr(universe: Universe, path: str | Path) -> str:
    """Write frame 0 as PQR so chainIDs and charges both survive a reload."""
    if not universe_has_charges(universe):
        raise ValueError("Cannot write PQR without per-atom charges")
    _ensure_pqr_radii(universe)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = universe.trajectory.frame
    universe.trajectory[0]
    try:
        lines = ["REMARK   PQR file written by KINSHIP\n"]
        lines.extend(
            _pqr_atom_line(atom, index)
            for index, atom in enumerate(universe.atoms, start=1)
        )
        output.write_text("".join(lines))
    finally:
        universe.trajectory[frame]
    return str(output)


def load_prepped_universe(path: str | Path, trajectory=None) -> Universe:
    """Load a prepped PDB or PQR, restoring chainIDs that the PQR parser stores as segids.

    ``trajectory`` is one file or a list of files, which are read back to back.
    """
    args = [str(path)]
    if isinstance(trajectory, (list, tuple)):
        args.append([str(item) for item in trajectory])
    elif trajectory is not None:
        args.append(str(trajectory))
    universe = Universe(*args)
    if str(path).lower().endswith(".pqr"):
        _promote_pqr_chain_ids(universe)
    return universe


def _promote_pqr_chain_ids(universe: Universe) -> None:
    """Copy PQR chain letters from segid onto chainIDs.

    The MDAnalysis PQR parser keeps the chain column as segid and does not
    create ``chainIDs``. Placeholder segids (``SYSTEM``) stay blank.
    """
    if hasattr(universe.atoms, "chainIDs") and any(
        chain_id_of_atom(atom) for atom in universe.atoms
    ):
        return
    if not hasattr(universe.atoms, "segids"):
        return
    letters = []
    for segid in universe.atoms.segids:
        text = str(segid or "").strip()
        letters.append("" if is_missing_chain_id(text) else text[:1])
    if not any(letters):
        return
    if hasattr(universe.atoms, "chainIDs"):
        universe.atoms.chainIDs = letters
    else:
        universe.add_TopologyAttr("chainIDs", letters)


def prepped_pdb_path(source_file: str) -> str:
    source = Path(source_file)
    return str(source.with_name(f"{source.stem}_prepped.pdb"))


def prepped_pqr_path(source_file: str) -> str:
    source = Path(source_file)
    return str(source.with_name(f"{source.stem}_prepped.pqr"))


def coordinate_file(source):
    """A file with coordinates for ``source``.

    That is ``source`` itself, or, for a topology without coordinates
    (prmtop, psf, ...), the prepped PDB or PQR that contact analysis wrote
    beside it when it assigned chains. None when neither exists.
    """
    if not source or not Path(source).is_file():
        return None
    for path in (str(source), prepped_pdb_path(str(source)), prepped_pqr_path(str(source))):
        if Path(path).is_file() and _has_coordinates(path, Path(path).stat().st_mtime):
            return path
    return None


@lru_cache(maxsize=64)
def _has_coordinates(path: str, _mtime: float) -> bool:
    try:
        Universe(path).atoms.positions
    except Exception:
        return False
    return True
