"""Shared constants for contact analysis."""

from kinship.chemistry.registry import (
    AROMATIC_RESIDUES,
    CATIONIC_RESIDUES,
    HYDROPHOBIC_RESIDUES,
    POLAR_RESIDUES,
    SALT_NEGATIVE_RESIDUES,
    SALT_POSITIVE_RESIDUES,
)
from kinship.core.endpoints import DEFAULT_WATER_NAMES

# Pre-filtering constants
MAX_CA_DIST = 20.0  # Maximum CA-CA distance to consider
MIN_SEQ_SEPARATION = 3  # Minimum sequence separation between residues
MAX_HEAVY_DIST = 6.0  # Max heavy atom distance for contact scoring

# Fast trajectory memory and score gates. Edit these here.
# An 8 Å water sphere is a few hundred molecules. A full solvent box is not.
MAX_WATER_MOLECULES = 8200
# Mean sigmoid score below this is dropped and is not reloaded from the hit log.
MIN_MEAN_CONTACT_SCORE = 0.1
# GRO residue numbers wrap at 100000, so a water can share a resid with the
# solute. Water contact IDs start here, plus the unique residue index.
WATER_CONTACT_ID_BASE = 1_000_000
# Density maxima sit on a 1 Å grid; a water can be farther than 1 Å from the
# voxel center. Used when assigning waters to clustered sites.
SITE_CUTOFF = 1.5
POLAR_ATOM_NAMES = ("N*", "O*", "SG", "P")  # Solute atoms used for water H-bonds

POSITIVE_SB_RESIDUES = SALT_POSITIVE_RESIDUES
NEGATIVE_SB_RESIDUES = SALT_NEGATIVE_RESIDUES