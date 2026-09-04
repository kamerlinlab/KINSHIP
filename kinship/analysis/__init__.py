"""
KINSHIP Analysis Module.

Provides statistical and machine learning analysis for interaction networks.

Submodules:
- regression: Statistical regression analysis (correlation, mutual information)
- classification: Statistical classification analysis (JS distance, mutual information)
- collective_variables: CV extraction utilities for MD trajectories

Usage:
    >>> from kinship.analysis import RegressionAnalyzer, ClassificationAnalyzer
    >>> from kinship.analysis.collective_variables import extract_rmsd, extract_distance
"""

from kinship.analysis.regression import (
    RegressionAnalyzer,
    analyze_regression,
)

from kinship.analysis.classification import (
    ClassificationAnalyzer,
    analyze_classification,
)
from kinship.analysis.conservation import (
    ConservationRecord,
    ConservationResult,
    IdentityConservation,
    SequenceConservation,
    SpatialSiteConservation,
    StructuralConservation,
)

from kinship.analysis.collective_variables import (
    extract_rmsd,
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
    normalize_cv,
)

__all__ = [
    # Regression analysis
    "RegressionAnalyzer",
    "analyze_regression",
    # Classification analysis
    "ClassificationAnalyzer",
    "analyze_classification",
    "ConservationRecord",
    "ConservationResult",
    "IdentityConservation",
    "SequenceConservation",
    "StructuralConservation",
    "SpatialSiteConservation",
    # Collective variable extraction
    "extract_rmsd",
    "extract_distance", 
    "extract_angle",
    "extract_dihedral",
    "extract_radius_of_gyration",
    "extract_custom",
    "normalize_cv",
]
