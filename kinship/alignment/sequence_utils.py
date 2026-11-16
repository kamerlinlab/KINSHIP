"""
Sequence utilities for KINSHIP alignment.

Provides functions for extracting sequences from PDB files and
converting between amino acid naming conventions.
"""

from typing import Dict, List, Tuple, Optional, Union

from kinship.chemistry.registry import PROTEIN_ONE_LETTER
from kinship.contacts.selections import macromolecule_selection
from kinship.preparation.prep_topology import labelled_universe

# Amino acid conversion dictionaries
ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    '-': '-', 'X': 'UNK',
}

THREE_TO_ONE = {
    **PROTEIN_ONE_LETTER,
    'UNK': 'X', 'ACE': 'X', 'NME': 'X',
}


def three_to_one_letter(residues: List[str]) -> str:
    """
    Convert three-letter amino acid codes to one-letter sequence.
    
    Args:
        residues: List of three-letter codes (e.g., ["MET", "LYS", "PHE"])
    
    Returns:
        One-letter sequence string (e.g., "MKF")
    """
    return ''.join(THREE_TO_ONE.get(res.upper(), 'X') for res in residues)


def sequence_from_topology(
    path: str,
    chain: Optional[str] = None,
    selection: Union[str, List[str], None] = None,
) -> Tuple[str, Dict[int, Tuple[str, int, str]]]:
    """One-letter sequence and residue map from any file MDAnalysis reads.

    Works for PDB, PQR, GRO, prmtop, psf, tpr, and other topologies. The
    residue map is sequence index (1-based) → (residue name, residue number,
    chain), as :class:`ResidueMapper` expects.

    A file without chain IDs gets them the way contact analysis assigns
    them (the first residue with each number is chain A, the next B, ...),
    so the residue map matches the chains on its contacts.

    Args:
        path: Structure or topology file.
        chain: Chain ID to read. When the file has no such chain, the first
            chain is used, with a warning.
        selection: Residues to read instead of ``chain``: an MDAnalysis
            selection, or a list of selections joined in that order (for
            example to put one subunit first). Only protein residues are kept.
    """
    import warnings

    universe = labelled_universe(path)
    protein = universe.select_atoms(
        f"{macromolecule_selection()} and not nucleic"
    )
    if selection is not None:
        parts = [selection] if isinstance(selection, str) else list(selection)
        residues, seen = [], set()
        for part in parts:
            for residue in (universe.select_atoms(part) & protein).residues:
                if residue.resindex not in seen:
                    seen.add(residue.resindex)
                    residues.append(residue)
        if not residues:
            raise ValueError(f"Selection {selection!r} matched no protein residues in {path}")
    else:
        residues = list(protein.residues)
        chains = [_residue_chain(residue) for residue in residues]
        if any(chains):
            if chain in chains:
                wanted = chain
            else:
                wanted = next(c for c in chains if c)
                if chain is not None:
                    warnings.warn(
                        f"{path} has no protein chain {chain!r}; reading chain {wanted!r}",
                        UserWarning,
                        stacklevel=2,
                    )
            residues = [residue for residue, value in zip(residues, chains) if value == wanted]
    sequence = three_to_one_letter([str(residue.resname) for residue in residues])
    residue_map = {
        index: (str(residue.resname), int(residue.resid), _residue_chain(residue))
        for index, residue in enumerate(residues, start=1)
    }
    return sequence, residue_map


def _residue_chain(residue) -> str:
    return str(getattr(residue.atoms[0], "chainID", "") or "").strip()
