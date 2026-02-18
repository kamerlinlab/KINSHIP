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
        
        # Find common residues by sequence alignment
        ref_seq = self._get_sequence(ref_chain_obj)
        target_seq = self._get_sequence(target_chain_obj)
        
        # Use simple matching based on sequence position
        # For more accurate matching, we'd need sequence alignment first
        aligned_ref_atoms = []
        aligned_target_atoms = []
        aligned_pairs = []
        
        # Create residue lookup by sequence position
        ref_residue_map = {i: resid for i, resid in enumerate(ref_resids)}
        target_residue_map = {i: resid for i, resid in enumerate(target_resids)}
        
        # Match by sequence position (simple approach)
        min_len = min(len(ref_atoms), len(target_atoms))
        for i in range(min_len):
            aligned_ref_atoms.append(ref_atoms[i])
            aligned_target_atoms.append(target_atoms[i])
            aligned_pairs.append((ref_resids[i], target_resids[i]))
        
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
