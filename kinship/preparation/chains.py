from collections import defaultdict
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase

from MDAnalysis import Universe

_CHAIN_LETTERS = ascii_uppercase + ascii_lowercase


def needs_chain_assignment(universe: Universe) -> bool:
    """Return True when the topology has no usable PDB chainIDs."""
    if len(universe.atoms) == 0:
        return False
    topology = getattr(universe, "_topology", None)
    if topology is None or not hasattr(topology, "chainIDs"):
        return True
    return all(not str(getattr(atom, "chainID", "") or "").strip() for atom in universe.atoms)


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


def write_prepped_pdb(universe: Universe, path: str | Path) -> str:
    """Write the current topology (frame 0 coordinates) as a PDB with assigned chains."""
    output = str(path)
    frame = universe.trajectory.frame
    universe.trajectory[0]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    universe.atoms.write(output)
    universe.trajectory[frame]
    return output


def prepped_pdb_path(source_file: str) -> str:
    source = Path(source_file)
    return str(source.with_name(f"{source.stem}_prepped.pdb"))
