"""
KINSHIP: A unified package for analyzing protein interaction networks.

This package combines the capabilities of KIN (Key Interaction Networks) 
and KIF (Key Interactions Finder) in an object-oriented framework.
"""

from kinship.core.interaction_network import InteractionNetwork, Interaction
from kinship.kin.kin_network import KINNetwork
from kinship.kif.kif_network import KIFNetwork
from kinship.core.kinship_network import KINSHIPNetwork

# Contact analysis module
from kinship.contacts import (
    InteractionType,
    ContactAnalyzer,
    ContactResult,
    BinaryScorer,
    SigmoidScorer,
)

# Analysis module
from kinship.analysis import (
    RegressionAnalyzer,
    analyze_regression,
)

__version__ = "0.1.0"
__all__ = [
    # Core network classes
    "InteractionNetwork",
    "Interaction",
    "KINNetwork", 
    "KIFNetwork",
    "KINSHIPNetwork",
    # Contact analysis
    "InteractionType",
    "ContactAnalyzer",
    "ContactResult",
    "BinaryScorer",
    "SigmoidScorer",
    # Analysis
    "RegressionAnalyzer",
    "analyze_regression",
]
