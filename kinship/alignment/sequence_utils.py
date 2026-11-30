"""
Sequence utilities for KINSHIP alignment.

Provides functions for extracting sequences from PDB files and
converting between amino acid naming conventions.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union

from kinship.chemistry.registry import NUCLEIC_ONE_LETTER, PROTEIN_ONE_LETTER
from kinship.contacts.selections import nucleic_selection, protein_selection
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


def nucleotide_letters(residues: List[str]) -> str:
    """Parent-base letters (A, C, G, T, U) of nucleotide residue names; N when unknown."""
    return ''.join(NUCLEIC_ONE_LETTER.get(res.upper(), 'N') for res in residues)


@dataclass(frozen=True)
class StructureSequence:
    """The sequences one structure contributes to an alignment.

    Protein and nucleic acid are separate blocks, because their letters
    overlap (A, C, G, T). ``residue_map`` is sequence index (1-based) →
    (residue name, residue number, chain) over the protein block followed by
    the nucleic-acid block, which is the order of the rows' letters in an MSA.
    """

    protein: str
    nucleic: str
    residue_map: Dict[int, Tuple[str, int, str]]

    @property
    def protein_map(self) -> Dict[int, Tuple[str, int, str]]:
        """``residue_map`` restricted to the protein block."""
        return {index: entry for index, entry in self.residue_map.items() if index <= len(self.protein)}


def sequence_from_topology(
    path: str,
    chain: Optional[str] = None,
    selection: Union[str, List[str], None] = None,
) -> StructureSequence:
    """Protein and nucleic-acid sequences and residue map from any file MDAnalysis reads.

    Works for PDB, PQR, GRO, prmtop, psf, tpr, and other topologies. The
    residue map is sequence index (1-based) → (residue name, residue number,
    chain), as :class:`ResidueMapper` expects, over the protein residues
    followed by the nucleic-acid residues.

    A file without chain IDs gets them the way contact analysis assigns
    them (the first residue with each number is chain A, the next B, ...),
    so the residue map matches the chains on its contacts.

    Args:
        path: Structure or topology file.
        chain: Protein chain ID to read. When the file has no such protein
            chain, the first protein chain is used, with a warning. Every
            nucleic-acid residue is read, in file order.
        selection: Residues to read instead: an MDAnalysis selection, or a
            list of selections joined in that order (for example to put one
            subunit first). Protein and nucleic-acid residues are kept, each
            in its own block in the order selected.
    """
    import warnings

    universe = labelled_universe(path)
    protein = universe.select_atoms(protein_selection())
    nucleic = universe.select_atoms(nucleic_selection())
    nucleic_indices = set(nucleic.residues.resindices.tolist())
    if selection is not None:
        parts = [selection] if isinstance(selection, str) else list(selection)
        residues, seen = [], set()
        for part in parts:
            for residue in (universe.select_atoms(part) & (protein | nucleic)).residues:
                if residue.resindex not in seen:
                    seen.add(residue.resindex)
                    residues.append(residue)
        if not residues:
            raise ValueError(
                f"Selection {selection!r} matched no protein or nucleic-acid residues in {path}"
            )
        nucleic_residues = [residue for residue in residues if residue.resindex in nucleic_indices]
        protein_residues = [residue for residue in residues if residue.resindex not in nucleic_indices]
    else:
        nucleic_residues = list(nucleic.residues)
        protein_residues = [
            residue for residue in protein.residues if residue.resindex not in nucleic_indices
        ]
        chains = [_residue_chain(residue) for residue in protein_residues]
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
            protein_residues = [
                residue for residue, value in zip(protein_residues, chains) if value == wanted
            ]
    residue_map = {
        index: (str(residue.resname), int(residue.resid), _residue_chain(residue))
        for index, residue in enumerate(protein_residues + nucleic_residues, start=1)
    }
    return StructureSequence(
        protein=three_to_one_letter([str(residue.resname) for residue in protein_residues]),
        nucleic=nucleotide_letters([str(residue.resname) for residue in nucleic_residues]),
        residue_map=residue_map,
    )


def _residue_chain(residue) -> str:
    return str(getattr(residue.atoms[0], "chainID", "") or "").strip()
