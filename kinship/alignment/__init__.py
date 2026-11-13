"""
KINSHIP Alignment Module.

Provides sequence and structure alignment, superposition, and residue mapping
for comparative contact analysis across homologous proteins.
"""

from kinship.alignment.msa import MSAAligner, MultipleSequenceAlignment
from kinship.alignment.superposition import Superposition, fit, superpose
from kinship.alignment.residue_mapping import ResidueMapper
from kinship.alignment.structure_alignment import align_structures

__all__ = [
    "MSAAligner",
    "MultipleSequenceAlignment",
    "Superposition",
    "fit",
    "superpose",
    "ResidueMapper",
    "align_structures",
]
