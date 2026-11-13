"""
Rank contacts against a collective variable (regression) or between states (classification).

Collective variables come from ``kinship.analysis.collective_variables``
(``extract_rmsd``, ``extract_distance``, ...). Conservation methods are in
``kinship.analysis.conservation``.

Usage:
    >>> from kinship.analysis import RegressionAnalyzer, ClassificationAnalyzer
    >>> from kinship.analysis.collective_variables import extract_rmsd, extract_distance
"""

from kinship.analysis.classification import ClassificationAnalyzer, analyze_classification
from kinship.analysis.regression import RegressionAnalyzer, analyze_regression

__all__ = [
    "RegressionAnalyzer",
    "analyze_regression",
    "ClassificationAnalyzer",
    "analyze_classification",
]
