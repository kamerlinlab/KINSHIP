"""Scoring functions for contact analysis."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


class Scorer(ABC):
    """Abstract base class for contact scorers."""
    
    @abstractmethod
    def score(self, distance: float) -> float:
        """Calculate score for a given distance.
        
        Args:
            distance: Distance between atoms in Ångströms.
            
        Returns:
            Contact score (0.0-1.0 range typically).
        """
        pass
    
    @abstractmethod
    def score_array(self, distances: np.ndarray) -> float:
        """Calculate aggregate score for an array of distances.
        
        Args:
            distances: Array of distances between atom pairs.
            
        Returns:
            Aggregated contact score.
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the scoring method."""
        pass


@dataclass
class BinaryScorer(Scorer):
    """
    KIN-style binary scoring: 1 if any distance is below cutoff, else 0.
    
    This scorer returns a discrete 0 or 1 based on whether the minimum
    distance falls below the cutoff threshold.
    
    Attributes:
        cutoff: Distance cutoff in Ångströms (default: 4.5).
    """
    
    cutoff: float = 4.5
    
    def score(self, distance: float) -> float:
        """Return 1.0 if distance <= cutoff, else 0.0."""
        return 1.0 if distance <= self.cutoff else 0.0
    
    def score_array(self, distances: np.ndarray) -> float:
        """Return 1.0 if minimum distance <= cutoff, else 0.0."""
        if distances.size == 0:
            return 0.0
        return 1.0 if np.min(distances) <= self.cutoff else 0.0
    
    @property
    def name(self) -> str:
        return "binary"


@dataclass
class SigmoidScorer(Scorer):
    """
    KIF/PyContact-style sigmoid scoring.
    
    Uses a sigmoid function to provide continuous scoring that smoothly
    transitions from 1 (close contact) to 0 (no contact).
    
    The function is: score = sum(1 / (1 + exp(steepness * (d - midpoint))))
    
    Attributes:
        midpoint: Distance at which score = 0.5 (default: 4.0 Å).
        steepness: Controls how sharp the sigmoid transition is (default: 5.0).
        dist_cutoff: Maximum distance to consider (default: 6.0 Å).
    """
    
    midpoint: float = 4.0
    steepness: float = 5.0
    dist_cutoff: float = 6.0
    
    def score(self, distance: float) -> float:
        """Calculate sigmoid score for a single distance."""
        if distance > self.dist_cutoff:
            return 0.0
        return 1.0 / (1.0 + np.exp(self.steepness * (distance - self.midpoint)))
    
    def score_array(self, distances: np.ndarray) -> float:
        """Calculate summed sigmoid score for all distances within cutoff."""
        if distances.size == 0:
            return 0.0
        
        # Filter by cutoff
        valid_distances = distances[distances <= self.dist_cutoff]
        if valid_distances.size == 0:
            return 0.0
        
        # Sum sigmoid scores
        scores = 1.0 / (1.0 + np.exp(self.steepness * (valid_distances - self.midpoint)))
        return round(float(np.sum(scores)), 4)
    
    @property
    def name(self) -> str:
        return "sigmoid"


def get_scorer(scoring_type: str, **kwargs) -> Scorer:
    """Factory function to create a scorer.
    
    Args:
        scoring_type: Either "binary" or "sigmoid".
        **kwargs: Additional parameters passed to the scorer constructor.
        
    Returns:
        Configured Scorer instance.
        
    Raises:
        ValueError: If scoring_type is not recognized.
    """
    if scoring_type.lower() == "binary":
        return BinaryScorer(**kwargs)
    elif scoring_type.lower() == "sigmoid":
        return SigmoidScorer(**kwargs)
    else:
        raise ValueError(
            f"Unknown scoring type: '{scoring_type}'. "
            f"Valid types: 'binary', 'sigmoid'"
        )
