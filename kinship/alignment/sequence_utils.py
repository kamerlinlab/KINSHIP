"""
Sequence utilities for KINSHIP alignment.

Provides functions for extracting sequences from PDB files and
converting between amino acid naming conventions.
"""

from typing import Dict, List, Tuple, Optional
from pathlib import Path

from kinship.chemistry.registry import PROTEIN_ONE_LETTER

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
    'MSE': 'M',
    'CSS': 'C',
    'UNK': 'X', 'ACE': 'X', 'NME': 'X',
}


def one_to_three_letter(sequence: str) -> List[str]:
    """
    Convert one-letter amino acid sequence to three-letter codes.
    
    Args:
        sequence: One-letter amino acid sequence (e.g., "MKFLI")
    
    Returns:
        List of three-letter codes (e.g., ["MET", "LYS", "PHE", "LEU", "ILE"])
    """
    return [ONE_TO_THREE.get(aa.upper(), 'UNK') for aa in sequence]


def three_to_one_letter(residues: List[str]) -> str:
    """
    Convert three-letter amino acid codes to one-letter sequence.
    
    Args:
        residues: List of three-letter codes (e.g., ["MET", "LYS", "PHE"])
    
    Returns:
        One-letter sequence string (e.g., "MKF")
    """
    return ''.join(THREE_TO_ONE.get(res.upper(), 'X') for res in residues)


def extract_sequence_from_pdb(
    pdb_file: str,
    chain_id: Optional[str] = None,
    include_residue_numbers: bool = False,
) -> Dict[str, any]:
    """
    Extract protein sequence from a PDB file.
    
    Args:
        pdb_file: Path to PDB file.
        chain_id: Specific chain to extract (default: first chain).
        include_residue_numbers: If True, also return residue numbers.
    
    Returns:
        Dictionary with:
            - 'sequence': One-letter amino acid sequence
            - 'residues': List of (resname, resid) tuples (if include_residue_numbers)
            - 'chain': Chain ID used
            - 'name': Structure name (from filename)
    """
    from Bio.PDB import PDBParser
    
    parser = PDBParser(QUIET=True)
    name = Path(pdb_file).stem
    structure = parser.get_structure(name, pdb_file)
    
    # Get first model
    model = structure[0]
    
    # Get chain
    chains = list(model.get_chains())
    if not chains:
        raise ValueError(f"No chains found in {pdb_file}")
    
    if chain_id:
        # Try to get specified chain, fall back to first chain
        try:
            chain = model[chain_id]
        except KeyError:
            # Chain not found, use first chain
            chain = chains[0]
            chain_id = chain.id
    else:
        chain = chains[0]
        chain_id = chain.id
    
    # Extract residues (skip non-amino acids like water, ions)
    residues = []
    sequence = []
    
    for residue in chain.get_residues():
        resname = residue.get_resname()
        resid = residue.get_id()[1]
        
        # Skip heteroatoms (water, ligands) unless they're modified residues
        if residue.get_id()[0] != ' ' and resname not in THREE_TO_ONE:
            continue
        
        one_letter = THREE_TO_ONE.get(resname.upper(), 'X')
        if one_letter == 'X' and resname not in ['UNK', 'ACE', 'NME']:
            continue  # Skip unknown residues
        
        sequence.append(one_letter)
        residues.append((resname, resid))
    
    result = {
        'sequence': ''.join(sequence),
        'chain': chain_id,
        'name': name,
    }
    
    if include_residue_numbers:
        result['residues'] = residues
    
    return result


def extract_sequences_from_pdbs(
    pdb_files: List[str],
    chain_ids: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Extract sequences from multiple PDB files.
    
    Args:
        pdb_files: List of paths to PDB files.
        chain_ids: Optional dict mapping filename to chain ID.
    
    Returns:
        Dictionary mapping structure names to sequences.
    """
    sequences = {}
    
    for pdb_file in pdb_files:
        name = Path(pdb_file).stem
        chain_id = chain_ids.get(name) if chain_ids else None
        
        try:
            result = extract_sequence_from_pdb(pdb_file, chain_id)
            sequences[result['name']] = result['sequence']
        except Exception as e:
            print(f"Warning: Could not extract sequence from {pdb_file}: {e}")
    
    return sequences


def get_residue_mapping_from_pdb(
    pdb_file: str,
    chain_id: Optional[str] = None,
) -> Dict[int, Tuple[str, int]]:
    """
    Get mapping from sequence position (1-indexed) to (resname, PDB resid).
    
    This handles gaps in PDB numbering by providing a mapping from
    continuous sequence indices to actual PDB residue numbers.
    
    Args:
        pdb_file: Path to PDB file.
        chain_id: Specific chain to use.
    
    Returns:
        Dict mapping sequence position (1,2,3...) to (resname, pdb_resid).
    """
    result = extract_sequence_from_pdb(pdb_file, chain_id, include_residue_numbers=True)
    
    mapping = {}
    for i, (resname, resid) in enumerate(result['residues'], start=1):
        mapping[i] = (resname, resid)
    
    return mapping


def sequence_from_topology(
    path: str,
    chain: Optional[str] = None,
    selection=None,
) -> Tuple[str, Dict[int, Tuple[str, int]]]:
    """One-letter sequence and residue map from any file MDAnalysis reads.

    Works for PDB, PQR, GRO, prmtop, psf, tpr, and other topologies. The
    residue map is sequence index (1-based) → (residue name, residue number),
    as :class:`ResidueMapper` expects.

    Args:
        path: Structure or topology file.
        chain: Chain ID to read. When the file has chain IDs but not this one,
            the first chain is used; without chain IDs, every protein residue.
        selection: Residues to read instead of ``chain``: an MDAnalysis
            selection, or a list of selections joined in that order (for
            example to put one subunit first). Only protein residues are kept.
    """
    from MDAnalysis import Universe

    from kinship.contacts.selections import macromolecule_selection

    universe = Universe(str(path))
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
        chains = [str(getattr(residue.atoms[0], "chainID", "") or "").strip() for residue in residues]
        if any(chains):
            wanted = chain if chain in chains else next(c for c in chains if c)
            residues = [residue for residue, value in zip(residues, chains) if value == wanted]
    sequence = three_to_one_letter([str(residue.resname) for residue in residues])
    residue_map = {
        index: (str(residue.resname), int(residue.resid))
        for index, residue in enumerate(residues, start=1)
    }
    return sequence, residue_map
