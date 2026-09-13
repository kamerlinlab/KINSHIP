"""Shared constants for contact analysis."""

DEFAULT_WATER_NAMES = frozenset({
    "WAT",
    "HOH",
    "TIP3",
    "TIP4",
    "TIP5",
    "SOL",
    "H2O",
})

# Pre-filtering constants
MAX_CA_DIST = 20.0  # Maximum CA-CA distance to consider
MIN_SEQ_SEPARATION = 3  # Minimum sequence separation between residues
MAX_HEAVY_DIST = 6.0  # Max heavy atom distance for contact scoring
POLAR_ATOM_NAMES = ("N*", "O*", "SG", "P")  # Solute atoms used for water H-bonds

# Amino acid definitions for interaction type classification
POSITIVE_SB_RESIDUES = ("LYS", "ARG", "HIP")
NEGATIVE_SB_RESIDUES = ("GLU", "ASP", "CYM")
HYDROPHOBIC_RESIDUES = ("ALA", "VAL", "LEU", "ILE", "PRO", "PHE", "CYS", "CYM", "MET", "TRP")
POLAR_RESIDUES  = ("SER", "THR", "ASN", "GLN", "CYS", "HIS", "HIE", "HID") #Leave room for custom residues?
# Aromatic residues for pi-pi and cation-pi detection
AROMATIC_RESIDUES = ("TYR", "PHE", "TRP", "HIS", "HIE", "HID", "HSD", "HSE", "HSP")
CATIONIC_RESIDUES = ("LYS", "ARG")