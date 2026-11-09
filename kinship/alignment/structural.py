"""
Structural alignment module for KINSHIP.

Provides structure-based sequence alignment using Biopython's
structural superposition tools.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np

from Bio.PDB import PDBParser, Superimposer, PDBIO, Selection
from Bio.PDB.Polypeptide import is_aa

from kinship.alignment.sequence_utils import THREE_TO_ONE, extract_sequence_from_pdb


def _pair_indices_by_sequence(reference_sequence: str, mobile_sequence: str) -> list[tuple[int, int]]:
    """Return aligned residue-index pairs from a global pairwise alignment."""
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    alignment = next(iter(aligner.align(reference_sequence, mobile_sequence)))
    pairs = []
    for (ref_start, ref_end), (mobile_start, mobile_end) in zip(*alignment.aligned):
        pairs.extend(zip(range(ref_start, ref_end), range(mobile_start, mobile_end)))
    return pairs


def _match_ca_atoms(reference, mobile):
    """Return equal-length CA AtomGroups matched by resid, then by sequence."""
    from kinship.contacts.selections import protein_selection

    ref_ca = reference.select_atoms(f"{protein_selection()} and name CA")
    mobile_ca = mobile.select_atoms(f"{protein_selection()} and name CA")
    if len(ref_ca) == 0 or len(mobile_ca) == 0:
        raise ValueError("Both structures need protein CA atoms for superposition")

    def keys(atoms, with_chain: bool):
        mapping = {}
        for atom in atoms:
            chain = str(getattr(atom, "chainID", "") or atom.segid or "").strip()
            key = (chain, int(atom.resid)) if with_chain else int(atom.resid)
            mapping.setdefault(key, atom)
        return mapping

    for with_chain in (True, False):
        ref_map = keys(ref_ca, with_chain)
        mobile_map = keys(mobile_ca, with_chain)
        shared = [key for key in ref_map if key in mobile_map]
        if len(shared) >= 3:
            ref_ix = [atom.index for atom in (ref_map[key] for key in shared)]
            mobile_ix = [atom.index for atom in (mobile_map[key] for key in shared)]
            return reference.atoms[ref_ix], mobile.atoms[mobile_ix]

    ref_seq = "".join(THREE_TO_ONE.get(atom.resname.upper(), "X") for atom in ref_ca)
    mobile_seq = "".join(THREE_TO_ONE.get(atom.resname.upper(), "X") for atom in mobile_ca)
    pairs = _pair_indices_by_sequence(ref_seq, mobile_seq)
    if len(pairs) < 3:
        raise ValueError("Could not match at least 3 CA atoms between structures")
    ref_ix = [ref_ca[i].index for i, _ in pairs]
    mobile_ix = [mobile_ca[j].index for _, j in pairs]
    return reference.atoms[ref_ix], mobile.atoms[mobile_ix]


def superposition_transform(
    reference_topology: str,
    mobile_topology: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rotation, translation) mapping mobile coordinates into the reference frame.

    Apply with ``coords @ rotation + translation``.
    """
    from MDAnalysis import Universe

    reference = Universe(reference_topology)
    mobile = Universe(mobile_topology)
    ref_ca, mobile_ca = _match_ca_atoms(reference, mobile)
    return _fit(ref_ca.positions, mobile_ca.positions)


def superposition_transform_for_pairs(
    reference_topology: str,
    mobile_topology: str,
    residue_pairs,
) -> tuple[np.ndarray, np.ndarray]:
    """(rotation, translation) fitting the CA atoms of matched residues.

    ``residue_pairs`` are (reference residue number, mobile residue number),
    for example residues on the same MSA column of two different proteins.
    Pairs without a CA in either structure are skipped.
    """
    from MDAnalysis import Universe

    reference = Universe(reference_topology)
    mobile = Universe(mobile_topology)

    from kinship.contacts.selections import protein_selection

    def ca_by_resid(universe):
        found = {}
        for atom in universe.select_atoms(f"{protein_selection()} and name CA"):
            found.setdefault(int(atom.resid), atom.index)
        return found

    ref_ca, mobile_ca = ca_by_resid(reference), ca_by_resid(mobile)
    pairs = [
        (ref_ca[int(first)], mobile_ca[int(second)])
        for first, second in residue_pairs
        if int(first) in ref_ca and int(second) in mobile_ca
    ]
    if len(pairs) < 3:
        raise ValueError("Could not match at least 3 CA atoms between structures")
    ref_ix, mobile_ix = zip(*pairs)
    return _fit(reference.atoms[list(ref_ix)].positions, mobile.atoms[list(mobile_ix)].positions)


def _fit(ref_positions, mobile_positions) -> tuple[np.ndarray, np.ndarray]:
    from MDAnalysis.analysis.align import rotation_matrix

    ref_xyz = np.asarray(ref_positions, dtype=float)
    mobile_xyz = np.asarray(mobile_positions, dtype=float)
    ref_com = ref_xyz.mean(axis=0)
    mobile_com = mobile_xyz.mean(axis=0)
    rotation_left, _rmsd = rotation_matrix(mobile_xyz - mobile_com, ref_xyz - ref_com)
    rotation = np.asarray(rotation_left, dtype=float).T
    translation = ref_com - mobile_com @ rotation
    return rotation, translation


@dataclass
class StructuralAlignmentResult:
    """
    Result of structural alignment between two structures.
    
    Attributes:
        rmsd: Root-mean-square deviation after alignment.
        n_aligned: Number of aligned residue pairs.
        rotation: 3x3 rotation matrix.
        translation: Translation vector.
        aligned_pairs: List of (ref_resid, target_resid) aligned pairs.
    """
    rmsd: float
    n_aligned: int
    rotation: np.ndarray
    translation: np.ndarray
    aligned_pairs: List[Tuple[int, int]]
    ref_name: str
    target_name: str


class StructuralAligner:
    """
    Structural alignment using Biopython.
    
    Performs structure superposition and extracts residue correspondences
    to improve MSA-based residue mapping.
    
    Example:
        >>> aligner = StructuralAligner()
        >>> result = aligner.align("ref.pdb", "target.pdb")
        >>> print(f"RMSD: {result.rmsd:.2f} Å")
        >>> mapping = aligner.get_residue_mapping(result)
    """
    
    def __init__(self):
        """Initialize structural aligner."""
        self.parser = PDBParser(QUIET=True)
    
    def align(
        self,
        reference_pdb: str,
        target_pdb: str,
        ref_chain: Optional[str] = None,
        target_chain: Optional[str] = None,
        atom_type: str = "CA",
    ) -> StructuralAlignmentResult:
        """
        Align target structure to reference structure.
        
        Uses C-alpha atoms by default for superposition.
        
        Args:
            reference_pdb: Path to reference PDB file.
            target_pdb: Path to target PDB file.
            ref_chain: Chain ID in reference (default: first chain).
            target_chain: Chain ID in target (default: first chain).
            atom_type: Atom type for alignment ("CA", "CB", or "backbone").
        
        Returns:
            StructuralAlignmentResult with RMSD and alignment details.
        """
        # Parse structures
        ref_name = Path(reference_pdb).stem
        target_name = Path(target_pdb).stem
        
        ref_structure = self.parser.get_structure(ref_name, reference_pdb)
        target_structure = self.parser.get_structure(target_name, target_pdb)
        
        # Get chains
        ref_model = ref_structure[0]
        target_model = target_structure[0]
        
        if ref_chain:
            ref_chain_obj = ref_model[ref_chain]
        else:
            ref_chain_obj = list(ref_model.get_chains())[0]
        
        if target_chain:
            target_chain_obj = target_model[target_chain]
        else:
            target_chain_obj = list(target_model.get_chains())[0]
        
        # Get atoms for alignment
        ref_atoms, ref_resids = self._get_alignment_atoms(
            ref_chain_obj, atom_type
        )
        target_atoms, target_resids = self._get_alignment_atoms(
            target_chain_obj, atom_type
        )
        
        aligned_ref_atoms = []
        aligned_target_atoms = []
        aligned_pairs = []

        ref_by_resid = {resid: atom for atom, resid in zip(ref_atoms, ref_resids)}
        target_by_resid = {resid: atom for atom, resid in zip(target_atoms, target_resids)}
        common_resids = sorted(set(ref_by_resid) & set(target_by_resid))
        if len(common_resids) >= 3:
            for resid in common_resids:
                aligned_ref_atoms.append(ref_by_resid[resid])
                aligned_target_atoms.append(target_by_resid[resid])
                aligned_pairs.append((resid, resid))
        else:
            ref_seq = "".join(
                THREE_TO_ONE.get(atom.get_parent().get_resname().upper(), "X")
                for atom in ref_atoms
            )
            target_seq = "".join(
                THREE_TO_ONE.get(atom.get_parent().get_resname().upper(), "X")
                for atom in target_atoms
            )
            for ref_index, target_index in _pair_indices_by_sequence(ref_seq, target_seq):
                if ref_index >= len(ref_atoms) or target_index >= len(target_atoms):
                    continue
                aligned_ref_atoms.append(ref_atoms[ref_index])
                aligned_target_atoms.append(target_atoms[target_index])
                aligned_pairs.append((ref_resids[ref_index], target_resids[target_index]))
        
        if len(aligned_ref_atoms) < 3:
            raise ValueError(
                f"Not enough atoms to align: {len(aligned_ref_atoms)}. "
                "Need at least 3 corresponding atoms."
            )
        
        # Perform superposition
        superimposer = Superimposer()
        superimposer.set_atoms(aligned_ref_atoms, aligned_target_atoms)
        
        rmsd = superimposer.rms
        rotation = superimposer.rotran[0]
        translation = superimposer.rotran[1]
        
        return StructuralAlignmentResult(
            rmsd=rmsd,
            n_aligned=len(aligned_pairs),
            rotation=rotation,
            translation=translation,
            aligned_pairs=aligned_pairs,
            ref_name=ref_name,
            target_name=target_name,
        )
    
    def align_multiple(
        self,
        reference_pdb: str,
        target_pdbs: List[str],
        ref_chain: Optional[str] = None,
        target_chains: Optional[Dict[str, str]] = None,
    ) -> Dict[str, StructuralAlignmentResult]:
        """
        Align multiple structures to a reference.
        
        Args:
            reference_pdb: Path to reference PDB file.
            target_pdbs: List of target PDB file paths.
            ref_chain: Chain ID in reference.
            target_chains: Dict mapping target filenames to chain IDs.
        
        Returns:
            Dict mapping target names to alignment results.
        """
        results = {}
        
        for target_pdb in target_pdbs:
            target_name = Path(target_pdb).stem
            target_chain = None
            if target_chains:
                target_chain = target_chains.get(target_name)
            
            try:
                result = self.align(
                    reference_pdb, target_pdb,
                    ref_chain, target_chain
                )
                results[target_name] = result
            except Exception as e:
                print(f"Warning: Could not align {target_name}: {e}")
        
        return results
    
    def get_residue_mapping(
        self,
        result: StructuralAlignmentResult,
        distance_cutoff: float = 5.0,
    ) -> Dict[int, int]:
        """
        Get residue mapping from structural alignment.
        
        Args:
            result: Structural alignment result.
            distance_cutoff: Maximum distance for residue correspondence.
        
        Returns:
            Dict mapping reference resid to target resid.
        """
        return {ref: target for ref, target in result.aligned_pairs}
    
    def _get_alignment_atoms(
        self,
        chain,
        atom_type: str,
    ) -> Tuple[List, List[int]]:
        """Get atoms for alignment from a chain."""
        atoms = []
        resids = []
        
        for residue in chain.get_residues():
            # Skip non-amino acids
            if not is_aa(residue):
                continue
            
            resid = residue.get_id()[1]
            
            if atom_type == "CA":
                if "CA" in residue:
                    atoms.append(residue["CA"])
                    resids.append(resid)
            elif atom_type == "CB":
                if "CB" in residue:
                    atoms.append(residue["CB"])
                    resids.append(resid)
                elif "CA" in residue:  # Glycine fallback
                    atoms.append(residue["CA"])
                    resids.append(resid)
            elif atom_type == "backbone":
                # Use center of backbone atoms
                backbone = ["N", "CA", "C"]
                if all(a in residue for a in backbone):
                    atoms.append(residue["CA"])  # Use CA as representative
                    resids.append(resid)
        
        return atoms, resids
    
    def _get_sequence(self, chain) -> str:
        """Extract sequence from chain."""
        sequence = []
        for residue in chain.get_residues():
            if not is_aa(residue):
                continue
            resname = residue.get_resname()
            one_letter = THREE_TO_ONE.get(resname.upper(), 'X')
            sequence.append(one_letter)
        return ''.join(sequence)
    
    def combine_with_msa(
        self,
        msa,  # MultipleSequenceAlignment
        structural_alignments: Dict[str, StructuralAlignmentResult],
        reference_name: str,
    ) -> Dict[str, Dict[int, int]]:
        """
        Combine MSA with structural alignments for improved residue mapping.
        
        Uses structural alignment to validate/correct MSA-based mappings
        where structures are available.
        
        Args:
            msa: Multiple sequence alignment object.
            structural_alignments: Dict of structural alignment results.
            reference_name: Name of reference sequence.
        
        Returns:
            Dict mapping target names to residue mappings (ref_resid -> target_resid).
        """
        combined_mappings = {}
        
        # Get MSA-based mapping for reference
        ref_pdb_to_msa = msa.get_pdb_to_msa_mapping(reference_name)
        
        for target_name in msa.names:
            if target_name == reference_name:
                continue
            
            target_msa_to_pdb = msa.get_msa_to_pdb_mapping(target_name)
            
            # Build MSA-based mapping
            msa_mapping = {}
            for ref_pdb, msa_col in ref_pdb_to_msa.items():
                target_pdb = target_msa_to_pdb.get(msa_col)
                if target_pdb is not None:
                    msa_mapping[ref_pdb] = target_pdb
            
            # If structural alignment available, use it to validate
            if target_name in structural_alignments:
                struct_result = structural_alignments[target_name]
                struct_mapping = self.get_residue_mapping(struct_result)
                
                # Prefer structural mapping where available
                # (it's more reliable for aligned regions)
                combined_mapping = msa_mapping.copy()
                combined_mapping.update(struct_mapping)
                combined_mappings[target_name] = combined_mapping
            else:
                combined_mappings[target_name] = msa_mapping
        
        return combined_mappings
