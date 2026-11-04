"""Shared constants for protein path graphs."""

PEPTIDE_CN_CUTOFF = 2.0
DISULFIDE_SG_CUTOFF = 2.5
CYS_NAMES = {"CYS", "CYX", "CYM", "CYS2"}
VALID_SCORES = {"occupancy", "conservation"}
NODE_CLASSES = ("isolated", "covalent_only", "contact_only", "both")
VALID_RESIDUE_REQUIRE = {"any", "all"}
