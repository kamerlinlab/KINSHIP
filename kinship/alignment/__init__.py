"""
KINSHIP Alignment Module.

Provides MSA computation, superposition, and residue mapping
for comparative contact analysis across homologous proteins.
"""

from kinship.alignment.msa import MSAAligner, MultipleSequenceAlignment
from kinship.alignment.superposition import Superposition, fit, superpose
from kinship.alignment.residue_mapping import ResidueMapper
from kinship.alignment.sequence_utils import (
    three_to_one_letter,
)

__all__ = [
    "MSAAligner",
    "MultipleSequenceAlignment",
    "Superposition",
    "fit",
    "superpose",
    "ResidueMapper",
    "three_to_one_letter",
]
