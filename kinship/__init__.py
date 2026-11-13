"""
KINSHIP: a unified package for analyzing protein interaction networks.

The names here are the ones most scripts need. Everything else is imported
from the subpackage that holds it, for example
``from kinship.analysis import RegressionAnalyzer``.
"""

from kinship.contacts import ContactAnalyzer
from kinship.core import (
    ContactResult,
    Endpoint,
    Interaction,
    InteractionNetwork,
    InteractionType,
    MoleculeKind,
)
from kinship.kif import KIFNetwork
from kinship.kin import KINNetwork
from kinship.protein_path import ProteinPathNetwork
from kinship.watcon import WatConNetwork

__version__ = "0.1.0"
__all__ = [
    "ContactAnalyzer",
    "ContactResult",
    "Endpoint",
    "Interaction",
    "InteractionNetwork",
    "InteractionType",
    "KIFNetwork",
    "KINNetwork",
    "MoleculeKind",
    "ProteinPathNetwork",
    "WatConNetwork",
]
