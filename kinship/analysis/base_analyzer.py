
"""
Base class for scoring analyzers.

Provides common functionality for ClassificationAnalyzer and RegressionAnalyzer,
eliminating code duplication while allowing subclasses to define their own
scoring methods.

This module implements:
- Common feature scaling and preparation
- Mutual information calculation with configurable backend
- Top/bottom interaction selection
- DataFrame and CSV export
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import csv

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


@dataclass
class BaseScoringAnalyzer(ABC):
    """
    Abstract base class for statistical scoring analyzers.
    
    Provides common methods for feature scaling, mutual information calculation,
    and results export. Subclasses define their own scoring methods (e.g., JS distance,
    linear correlation) and implement abstract methods to hook into the base logic.
    
    Subclasses must define:
    - _get_score_dict(method_name) → Dict[str, float]: Return the appropriate score dict
    - _get_default_method() → str: Return the default scoring method name
    - _prepare_data() (in __post_init__): Set up feature matrices
    
    Subclasses may override:
    - _scale_features(): Custom feature scaling logic
    - _add_extra_columns_to_dataframe(): Add method-specific columns to summary DataFrame
    """
    
    # Common optional parameters
    out_dir: str = ""
    scale_features: bool = True
    
    # Common internal attributes (initialized by subclass-specific _prepare_data)
    feature_names: List[str] = field(default_factory=list, init=False)
    _scaled_features_df: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)
    
    # Results (populated by calculation methods)
    mutual_infos: Dict[str, float] = field(default_factory=dict, init=False)
    
    def __post_init__(self):
        """
        Common initialization logic.
        
        Subclasses should override to implement their specific data preparation,
        then call super().__post_init__() to ensure output directory creation.
        """
        # Prepare output directory
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def _get_score_dict(self, method: str) -> Dict[str, float]:
        """
        Get the score dictionary for a given method.
        
        Args:
            method: Name of the scoring method (e.g., "js_distance", "correlation").
        
        Returns:
            Dictionary mapping feature names to scores.
            
        Raises:
            ValueError: If method is not supported by this analyzer.
        """
        pass
    
    @abstractmethod
    def _get_default_method(self) -> str:
        """
        Get the default scoring method for this analyzer.
        
        Returns:
            Name of the default method (e.g., "js_distance" for ClassificationAnalyzer).
        """
        pass
    
    def _scale_features(self) -> pd.DataFrame:
        """
        Scale features with MinMaxScaler to [0, 1] range.
        
        This method should be called by subclasses after they've set up
        self._features_df. Uses MinMaxScaler and handles constant features.
        
        Returns:
            DataFrame with scaled features (same columns as input).
        """
        scaler = MinMaxScaler()
        feature_values = self._get_raw_features().to_numpy()
        
        # Handle edge case of constant features
        with np.errstate(divide='ignore', invalid='ignore'):
            scaled_values = scaler.fit_transform(feature_values)
            # Replace NaN with 0 (from constant features)
            scaled_values = np.nan_to_num(scaled_values, nan=0.0)
        
        return pd.DataFrame(scaled_values, columns=self.feature_names)
    
    @abstractmethod
    def _get_raw_features(self) -> pd.DataFrame:
        """
        Get the raw (unscaled) feature DataFrame.
        
        Subclasses must implement this to return their feature matrix.
        
        Returns:
            DataFrame with features (columns are feature_names).
        """
        pass
    
    def calc_mutual_information(self, save_result: bool = False) -> Dict[str, float]:
        """
        Calculate mutual information between each feature and target.
        
        Uses sklearn's mutual_info_classif (for classification) or
        mutual_info_regression (for regression) as configured by subclass.
        
        Results are rescaled from log to linear scale (following KIF convention).
        
        Args:
            save_result: If True and out_dir is set, save to CSV file.
        
        Returns:
            Dictionary mapping feature names to mutual information scores,
            sorted by value (highest first).
        """
        # Subclass must provide features and labels/target
        features_array, labels_or_target = self._get_data_for_mutual_info()
        
        # Use subclass-specific MI function
        mi_raw = self._compute_mutual_info(features_array, labels_or_target)
        
        # Rescale from log to linear (following KIF)
        mi_rescaled = np.around(np.exp(mi_raw) - 1, 5)
        
        # Create dictionary
        mutual_infos = dict(zip(self.feature_names, mi_rescaled))
        
        # Sort by value (highest first)
        self.mutual_infos = dict(
            sorted(mutual_infos.items(), key=lambda x: x[1], reverse=True)
        )
        
        print("Mutual information scores calculated.")
        
        if save_result and self.out_dir:
            out_file = Path(self.out_dir) / "Mutual_Information_Per_Feature_Scores.csv"
            self._write_scores_to_file(self.mutual_infos, out_file)
            print(f"Results saved to: {out_file}")
        
        return self.mutual_infos
    
    @abstractmethod
    def _get_data_for_mutual_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and labels/target for mutual information calculation.
        
        Returns:
            Tuple of (features_array, labels_or_target_array).
        """
        pass
    
    @abstractmethod
    def _compute_mutual_info(
        self, 
        features_array: np.ndarray, 
        labels_or_target: np.ndarray
    ) -> np.ndarray:
        """
        Compute mutual information using subclass-specific function.
        
        Args:
            features_array: Shape (n_samples, n_features)
            labels_or_target: Shape (n_samples,)
        
        Returns:
            Array of MI values, shape (n_features,)
        """
        pass
    
    def get_top_interactions(
        self, 
        n: int = 10, 
        method: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Get top N interactions by importance score.
        
        Args:
            n: Number of top interactions to return.
            method: Scoring method to use. If None, uses default method.
        
        Returns:
            List of (interaction_name, score) tuples, sorted by score (highest first).
        """
        if method is None:
            method = self._get_default_method()
        
        scores = self._get_score_dict(method)
        
        if not scores:
            if method in ("js_distance", "js") and hasattr(self, "calc_js_distances"):
                self.calc_js_distances()
            elif method in ("correlation",) and hasattr(self, "calc_linear_correlation"):
                self.calc_linear_correlation()
            elif method in ("mutual_info", "mi"):
                self.calc_mutual_information()
            scores = self._get_score_dict(method)

        if not scores:
            raise ValueError(f"No scores available for method '{method}'.")
        
        return list(scores.items())[:n]
    
    def get_bottom_interactions(
        self, 
        n: int = 10, 
        method: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Get bottom N interactions by importance score.
        
        Useful for finding interactions that do NOT differentiate/correlate
        (potential control or invariant interactions).
        
        Args:
            n: Number of bottom interactions to return.
            method: Scoring method to use. If None, uses default method.
        
        Returns:
            List of (interaction_name, score) tuples, sorted by score (lowest first).
        """
        if method is None:
            method = self._get_default_method()
        
        scores = self._get_score_dict(method)
        
        if not scores:
            if method in ("js_distance", "js") and hasattr(self, "calc_js_distances"):
                self.calc_js_distances()
            elif method in ("correlation",) and hasattr(self, "calc_linear_correlation"):
                self.calc_linear_correlation()
            elif method in ("mutual_info", "mi"):
                self.calc_mutual_information()
            scores = self._get_score_dict(method)

        if not scores:
            raise ValueError(f"No scores available for method '{method}'.")
        
        sorted_items = list(scores.items())
        return sorted_items[-n:][::-1]  # Reverse to show lowest first
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Create summary DataFrame with all calculated scores.
        
        Base implementation includes feature column and mutual information.
        Subclasses can override to add method-specific columns.
        
        Returns:
            DataFrame with summary data.
        """
        data = {'feature': self.feature_names}
        
        if self.mutual_infos:
            data['mutual_information'] = [
                self.mutual_infos.get(f, np.nan)
                for f in self.feature_names
            ]
        
        # Add subclass-specific columns
        self._add_extra_columns_to_dataframe(data)
        
        df = pd.DataFrame(data)
        
        # Sort by first available scoring method
        sort_col = self._get_sort_column(df)
        if sort_col:
            df = df.sort_values(sort_col, ascending=False, key=abs)
        
        return df
    
    def _add_extra_columns_to_dataframe(self, data: Dict[str, List]) -> None:
        """
        Hook for subclasses to add method-specific columns to summary DataFrame.
        
        Args:
            data: Dictionary to add columns to (will be converted to DataFrame).
        """
        pass
    
    def _get_sort_column(self, df: pd.DataFrame) -> Optional[str]:
        """
        Hook for subclasses to specify which column to sort by.
        
        Args:
            df: The summary DataFrame being constructed.
        
        Returns:
            Column name to sort by, or None for no sorting.
        """
        # By default, sort by mutual information if available
        if 'mutual_information' in df.columns:
            return 'mutual_information'
        return None
    
    def to_csv(self, filepath: str) -> None:
        """
        Export results to CSV file.
        
        Args:
            filepath: Path to output CSV file.
        """
        df = self.to_dataframe()
        df.to_csv(filepath, index=False, float_format="%.2f")
        print(f"Results saved to: {filepath}")
    
    @staticmethod
    def _write_scores_to_file(scores: Dict[str, float], filepath: Path) -> None:
        """
        Write per-feature scores to CSV file.
        
        Args:
            scores: Dictionary mapping feature names to scores.
            filepath: Path to output CSV file.
        """
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Feature', 'Score'])
            writer.writerows(
                (feature, f"{score:.2f}" if isinstance(score, (float, np.floating)) else score)
                for feature, score in scores.items()
            )
