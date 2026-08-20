"""
KINSHIP: A unified package for analyzing protein interaction networks.

This package combines the capabilities of KIN (Key Interaction Networks) 
and KIF (Key Interactions Finder) in an object-oriented framework.
"""

from kinship.core.interaction_network import InteractionNetwork
from kinship.contacts.detectors.base import Interaction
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
    ClassificationAnalyzer,
    analyze_classification,
)

# Visualization module
from kinship.visualization import (
    export_network_to_pymol,
    export_conserved_network_to_pymol,
    export_full_network_to_pymol,
    subtract_networks,
    add_networks,
    intersect_networks,
    NetworkOperationResult,
)

# KIN shared network analysis
from kinship.kin import SharedNetworkAnalyzer, SharedNetworkResult

# Ligand interaction analysis (AP-Net)
from kinship.ligand import (
    APNetPredictor,
    LigandInteractionAnalyzer,
    LigandInteractionResult,
    InteractionClassifier,
    SAPTComponents,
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
    "ClassificationAnalyzer",
    "analyze_classification",
    # Visualization & Network operations
    "export_network_to_pymol",
    "export_conserved_network_to_pymol",
    "export_full_network_to_pymol",
    "subtract_networks",
    "add_networks",
    "intersect_networks",
    "NetworkOperationResult",
    # Shared network analysis
    "SharedNetworkAnalyzer",
    "SharedNetworkResult",
    # Ligand interaction analysis (AP-Net)
    "APNetPredictor",
    "LigandInteractionAnalyzer",
    "LigandInteractionResult",
    "InteractionClassifier",
    "SAPTComponents",
]
