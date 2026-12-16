"""Contact detection in structures and trajectories, and readers for KIN and KIF files.

Results are ``kinship.core.ContactResult`` objects.
"""

from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.contacts.legacy_loaders import load_kif, load_kin_md, load_kin_pdb, load_legacy
from kinship.contacts.scorers import BinaryScorer, Scorer, SigmoidScorer

__all__ = [
    "ContactAnalyzer",
    "Scorer",
    "BinaryScorer",
    "SigmoidScorer",
    "load_legacy",
    "load_kin_pdb",
    "load_kin_md",
    "load_kif",
]
