"""
KINSHIP Alignment Module.

Provides MSA computation, structural alignment, and residue mapping
for comparative contact analysis across homologous proteins.
"""

from kinship.alignment.msa import MSAAligner, MultipleSequenceAlignment
from kinship.alignment.structural import StructuralAligner, superposition_transform
from kinship.alignment.residue_mapping import ResidueMapper
from kinship.alignment.sequence_utils import (
    extract_sequence_from_pdb,
    one_to_three_letter,
    three_to_one_letter,
)

__all__ = [
    "MSAAligner",
    "MultipleSequenceAlignment",
    "StructuralAligner",
    "superposition_transform", 
    "ResidueMapper",
    "extract_sequence_from_pdb",
    "one_to_three_letter",
    "three_to_one_letter",
]
