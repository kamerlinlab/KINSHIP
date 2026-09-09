"""
Regression analysis for KINSHIP.

Provides statistical analysis to identify interactions that correlate with
continuous target variables (collective variables) from MD trajectories.

This module implements the statistical metrics from KIF's RegressionStatModel:
- Linear (Pearson) correlation
- Mutual information for non-linear relationships

The analysis works directly with ContactResult objects and numpy arrays,
eliminating the need for separate target files.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import csv

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_regression

from kinship.analysis.base_analyzer import BaseScoringAnalyzer


@dataclass(init=False)
class RegressionAnalyzer(BaseScoringAnalyzer):
    """
    Statistical regression analysis for contact-target relationships.
    
    Identifies which molecular interactions correlate most strongly with
    a continuous target variable (e.g., RMSD, distance, angle).
    
    Implements KIF's statistical metrics:
    - Linear (Pearson) correlation between contact scores and target
    - Mutual information to capture non-linear relationships
    
    Attributes:
        contact_result: ContactResult with frame-by-frame interaction scores.
        target_values: 1D array of target values, one per frame.
        feature_names: List of interaction/feature names.
        linear_correlations: Dict of feature→correlation (after calculation).
        mutual_infos: Dict of feature→mutual info (after calculation).
    
    Example:
        >>> from kinship.contacts import ContactAnalyzer
        >>> from kinship.analysis import RegressionAnalyzer
        >>> from kinship.analysis.collective_variables import extract_rmsd
        >>> 
        >>> # Analyze contacts
        >>> analyzer = ContactAnalyzer(scoring="sigmoid")
        >>> result = analyzer.analyze_trajectory("prot.prmtop", "traj.dcd")
        >>> 
        >>> # Extract CV from the same trajectory
        >>> rmsd = extract_rmsd(analyzer.universe)
        >>> 
        >>> # Statistical analysis
        >>> reg = RegressionAnalyzer(result, target_values=rmsd)
        >>> correlations = reg.calc_linear_correlation()
        >>> top_10 = reg.get_top_interactions(n=10, method="correlation")
    """
    
    # Required inputs (use None defaults to satisfy dataclass field ordering)
    contact_result: Optional["ContactResult"] = None
    target_values: Optional[np.ndarray] = None
    
    # Generated during initialization
    _features_df: pd.DataFrame = field(init=False)
    
    # Results (populated by calculation methods)
    linear_correlations: Dict[str, float] = field(default_factory=dict)

    def __init__(
        self,
        contact_result: Optional["ContactResult"] = None,
        target_values: Optional[np.ndarray] = None,
        out_dir: str = "",
        scale_features: bool = True,
        score_channel: Optional[str] = None,
    ):
        self.contact_result = contact_result
        self.target_values = target_values
        self.out_dir = out_dir
        self.scale_features = scale_features
        self.score_channel = score_channel
        self.feature_names = []
        self._scaled_features_df = pd.DataFrame()
        self.linear_correlations = {}
        self.mutual_infos = {}
        self.__post_init__()
    
    def __post_init__(self):
        """Validate inputs and prepare feature matrix."""
        # Validate required parameters are provided
        if self.contact_result is None:
            raise TypeError(
                "RegressionAnalyzer requires 'contact_result' parameter. "
                "Pass a ContactResult object with frame-by-frame scores."
            )
        
        if self.target_values is None:
            raise TypeError(
                "RegressionAnalyzer requires 'target_values' parameter. "
                "Pass a 1D numpy array with target values for each frame."
            )

        self.target_values = np.asarray(self.target_values)
        if self.target_values.ndim != 1:
            raise ValueError("target_values must be a 1D array")
        
        # Validate contact_result has scores
        observations = self.contact_result.get_score_channel(self.score_channel)
        if observations is None:
            raise ValueError(
                "ContactResult must have scores for the requested channel. "
                "Ensure you analyzed a trajectory with multiple frames."
            )
        
        # Validate frame count matches
        n_frames = len(observations)
        n_targets = len(self.target_values)
        
        if n_frames != n_targets:
            raise ValueError(
                f"Number of frames ({n_frames}) does not match "
                f"number of target values ({n_targets}). "
                "Ensure target_values has one value per trajectory frame."
            )
        
        # Extract feature names and DataFrame
        self.feature_names = list(observations.columns)
        self._features_df = observations.copy()
        
        # Scale features if requested (like KIF does)
        if self.scale_features:
            self._scaled_features_df = self._scale_features()
        else:
            self._scaled_features_df = self._features_df.copy()
        
        # Call parent __post_init__ to set up output directory
        super().__post_init__()
        
        print(f"Regression analysis prepared:")
        print(f"  Frames: {len(self.target_values)}")
        print(f"  Total features: {len(self.feature_names)}")
        print(f"  Target value range: {self.target_values.min():.3f} - {self.target_values.max():.3f}")
    
    def _get_raw_features(self) -> pd.DataFrame:
        """Get the raw (unscaled) feature DataFrame."""
        return self._features_df
    
    def _get_data_for_mutual_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and target for mutual information calculation."""
        features_array = self._scaled_features_df.to_numpy()
        return features_array, self.target_values
    
    def _compute_mutual_info(
        self, 
        features_array: np.ndarray, 
        labels_or_target: np.ndarray
    ) -> np.ndarray:
        """Compute mutual information using mutual_info_regression."""
        return mutual_info_regression(features_array, labels_or_target)
    
    def _get_score_dict(self, method: str) -> Dict[str, float]:
        """Get the score dictionary for a given method."""
        if method == "correlation":
            return self.linear_correlations
        elif method in ("mutual_info", "mi"):
            return self.mutual_infos
        else:
            raise ValueError(f"Unknown method: {method}. Use 'correlation' or 'mutual_info'")
    
    def _get_default_method(self) -> str:
        """Get the default scoring method for RegressionAnalyzer."""
        return "correlation"
    
    def _add_extra_columns_to_dataframe(self, data: Dict[str, List]) -> None:
        """Add linear correlation and occupancy columns."""
        if self.linear_correlations:
            data['linear_correlation'] = [
                self.linear_correlations.get(f, np.nan) 
                for f in self.feature_names
            ]
            data['abs_correlation'] = [
                abs(self.linear_correlations.get(f, np.nan))
                for f in self.feature_names
            ]
        
        # Add occupancy from contact result
        occupancies = self.contact_result.get_occupancies()
        data['occupancy'] = [
            occupancies.get(f, np.nan)
            for f in self.feature_names
        ]
    
    def _get_sort_column(self, df: pd.DataFrame) -> Optional[str]:
        """Sort by linear correlation if available, otherwise mutual information."""
        if 'abs_correlation' in df.columns:
            return 'abs_correlation'
        return super()._get_sort_column(df)
    

    
    def calc_linear_correlation(self, save_result: bool = False) -> Dict[str, float]:
        """
        Calculate Pearson correlation coefficient between each feature and target.
        
        Measures linear relationship between contact scores and target variable.
        Results are sorted by absolute correlation value.
        
        Args:
            save_result: If True and out_dir is set, save to CSV file.
        
        Returns:
            Dictionary mapping feature names to correlation coefficients,
            sorted by absolute value (highest first).
            
        Note:
            Uses the unscaled feature values for correlation calculation,
            as scaling doesn't affect Pearson correlation.
        """
        target = self.target_values
        features = self._features_df
        
        # Calculate correlation for each feature
        correlations = {}
        for feature in self.feature_names:
            feature_values = features[feature].to_numpy()
            
            # Handle constant features (would give NaN correlation)
            if np.std(feature_values) == 0:
                correlations[feature] = 0.0
            else:
                # Pearson correlation
                corr = np.corrcoef(feature_values, target)[0, 1]
                correlations[feature] = float(np.round(corr, 5))
        
        # Sort by absolute value
        self.linear_correlations = dict(
            sorted(correlations.items(), 
                   key=lambda x: abs(x[1]), 
                   reverse=True)
        )
        
        print("Linear correlations calculated.")
        
        if save_result and self.out_dir:
            out_file = Path(self.out_dir) / "Linear_Correlations_Per_Feature_Scores.csv"
            self._write_scores_to_file(self.linear_correlations, out_file)
            print(f"Results saved to: {out_file}")
        
        return self.linear_correlations
    
    def summarize(self) -> None:
        """Print a summary of the analysis."""
        print("\n" + "=" * 60)
        print("Regression Analysis Summary")
        print("=" * 60)
        print(f"Number of frames: {len(self.target_values)}")
        print(f"Number of features: {len(self.feature_names)}")
        print(f"Target value range: {self.target_values.min():.3f} - {self.target_values.max():.3f}")
        print(f"Target value mean: {self.target_values.mean():.3f} ± {self.target_values.std():.3f}")
        
        if self.linear_correlations:
            print("\nTop 5 by Linear Correlation:")
            for name, score in self.get_top_interactions(5, "correlation"):
                print(f"  {name}: {score:+.4f}")
        
        if self.mutual_infos:
            print("\nTop 5 by Mutual Information:")
            for name, score in self.get_top_interactions(5, "mutual_info"):
                print(f"  {name}: {score:.4f}")
        
        print("=" * 60 + "\n")



def analyze_regression(
    contact_result: "ContactResult",
    target_values: np.ndarray,
    methods: List[str] = None,
    out_dir: str = "",
) -> RegressionAnalyzer:
    """
    Convenience function to perform regression analysis.
    
    Args:
        contact_result: ContactResult with frame-by-frame scores.
        target_values: 1D array of target values.
        methods: List of methods to run. Default is ["correlation", "mutual_info"].
        out_dir: Optional directory for saving results.
    
    Returns:
        RegressionAnalyzer with calculated scores.
        
    Example:
        >>> analyzer = analyze_regression(result, rmsd_values)
        >>> print(analyzer.get_top_interactions(10))
    """
    if methods is None:
        methods = ["correlation", "mutual_info"]
    
    reg = RegressionAnalyzer(
        contact_result=contact_result,
        target_values=target_values,
        out_dir=out_dir,
    )
    
    if "correlation" in methods:
        reg.calc_linear_correlation(save_result=bool(out_dir))
    
    if "mutual_info" in methods:
        reg.calc_mutual_information(save_result=bool(out_dir))
    
    return reg
