"""
Contact analysis module for KINSHIP.

This module provides unified contact detection functionality supporting both
discrete (KIN-style) and continuous (KIF-style) scoring approaches.
"""

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.constants import DEFAULT_WATER_NAMES
from kinship.contacts.scorers import Scorer, BinaryScorer, SigmoidScorer
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.serialization import save, load
from kinship.contacts.legacy_loaders import (
    load_kin_pdb,
    load_kin_md,
    load_kif,
    load_legacy,
)
from kinship.contacts.detectors import (
    InteractionDetector,
    BasePairDetector,
    BaseStackingDetector,
    SaltBridgeDetector,
    HydrogenBondDetector,
    HydrophobicDetector,
    PiPiDetector,
    CationPiDetector,
    VanDerWaalsDetector,
)

__all__ = [
    # Interaction types
    "InteractionType",
    "DEFAULT_WATER_NAMES",
    # Scorers
    "Scorer",
    "BinaryScorer",
    "SigmoidScorer",
    # Analyzers
    "ContactAnalyzer",
    "ContactResult",
    # Serialization
    "save",
    "load",
    # Legacy format loaders
    "load_kin_pdb",
    "load_kin_md",
    "load_kif",
    "load_legacy",
    # Detectors
    "InteractionDetector",
    "BasePairDetector",
    "BaseStackingDetector",
    "SaltBridgeDetector",
    "HydrogenBondDetector",
    "HydrophobicDetector",
    "PiPiDetector",
    "CationPiDetector",
    "VanDerWaalsDetector",
]
