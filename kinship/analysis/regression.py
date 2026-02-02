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


@dataclass
class RegressionAnalyzer:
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
    
    # Required inputs
    contact_result: "ContactResult"  # Forward reference
    target_values: np.ndarray
    
    # Optional parameters
    out_dir: str = ""
    scale_features: bool = True
    
    # Generated during initialization
    feature_names: List[str] = field(init=False)
    _features_df: pd.DataFrame = field(init=False)
    _scaled_features_df: pd.DataFrame = field(init=False)
    
    # Results (populated by calculation methods)
    linear_correlations: Dict[str, float] = field(default_factory=dict)
    mutual_infos: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate inputs and prepare feature matrix."""
        # Validate contact_result has scores
        if self.contact_result.scores is None:
            raise ValueError(
                "ContactResult must have scores DataFrame. "
                "Ensure you analyzed a trajectory with multiple frames."
            )
        
        # Validate frame count matches
        n_frames = len(self.contact_result.scores)
        n_targets = len(self.target_values)
        
        if n_frames != n_targets:
            raise ValueError(
                f"Number of frames ({n_frames}) does not match "
                f"number of target values ({n_targets}). "
                "Ensure target_values has one value per trajectory frame."
            )
        
        # Extract feature names and DataFrame
        self.feature_names = list(self.contact_result.scores.columns)
        self._features_df = self.contact_result.scores.copy()
        
        # Scale features if requested (like KIF does)
        if self.scale_features:
            self._scaled_features_df = self._scale_features()
        else:
            self._scaled_features_df = self._features_df.copy()
        
        # Prepare output directory
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
    
    def _scale_features(self) -> pd.DataFrame:
        """
        Scale features with MinMaxScaler to [0, 1] range.
        
        This is important for consistent bandwidth in KDE calculations
        and for fair comparison across features.
        
        Returns:
            DataFrame with scaled features.
        """
        scaler = MinMaxScaler()
        feature_values = self._features_df.to_numpy()
        
        # Handle edge case of constant features
        with np.errstate(divide='ignore', invalid='ignore'):
            scaled_values = scaler.fit_transform(feature_values)
            # Replace NaN with 0 (from constant features)
            scaled_values = np.nan_to_num(scaled_values, nan=0.0)
        
        return pd.DataFrame(
            scaled_values, 
            columns=self.feature_names
        )
    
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
    
    def calc_mutual_information(self, save_result: bool = False) -> Dict[str, float]:
        """
        Calculate mutual information between each feature and target.
        
        Captures both linear and non-linear relationships between contact
        scores and target variable. Uses sklearn's mutual_info_regression.
        
        Results are rescaled from log to linear scale (following KIF).
        
        Args:
            save_result: If True and out_dir is set, save to CSV file.
        
        Returns:
            Dictionary mapping feature names to mutual information scores,
            sorted by value (highest first).
        """
        # Use scaled features for MI (as KIF does)
        features_array = self._scaled_features_df.to_numpy()
        target = self.target_values
        
        # Calculate mutual information
        mi_raw = mutual_info_regression(features_array, target)
        
        # Rescale from log to linear (following KIF)
        mi_rescaled = np.around(np.exp(mi_raw) - 1, 5)
        
        # Create dictionary
        mutual_infos = dict(zip(self.feature_names, mi_rescaled))
        
        # Sort by value
        self.mutual_infos = dict(
            sorted(mutual_infos.items(),
                   key=lambda x: x[1],
                   reverse=True)
        )
        
        print("Mutual information scores calculated.")
        
        if save_result and self.out_dir:
            out_file = Path(self.out_dir) / "Mutual_Information_Per_Feature_Scores.csv"
            self._write_scores_to_file(self.mutual_infos, out_file)
            print(f"Results saved to: {out_file}")
        
        return self.mutual_infos
    
    def get_top_interactions(
        self, 
        n: int = 10, 
        method: str = "correlation"
    ) -> List[Tuple[str, float]]:
        """
        Get top N interactions by importance score.
        
        Args:
            n: Number of top interactions to return.
            method: Scoring method to use.
                   - "correlation": Linear correlation (default)
                   - "mutual_info": Mutual information
        
        Returns:
            List of (interaction_name, score) tuples.
        """
        if method == "correlation":
            if not self.linear_correlations:
                self.calc_linear_correlation()
            scores = self.linear_correlations
        elif method in ("mutual_info", "mi"):
            if not self.mutual_infos:
                self.calc_mutual_information()
            scores = self.mutual_infos
        else:
            raise ValueError(f"Unknown method: {method}. Use 'correlation' or 'mutual_info'")
        
        return list(scores.items())[:n]
    
    def get_bottom_interactions(
        self, 
        n: int = 10, 
        method: str = "correlation"
    ) -> List[Tuple[str, float]]:
        """
        Get bottom N interactions by importance score.
        
        Useful for finding interactions that are NOT correlated with
        the target (potential control/reference interactions).
        
        Args:
            n: Number of bottom interactions to return.
            method: Scoring method to use.
        
        Returns:
            List of (interaction_name, score) tuples.
        """
        if method == "correlation":
            if not self.linear_correlations:
                self.calc_linear_correlation()
            scores = self.linear_correlations
        elif method in ("mutual_info", "mi"):
            if not self.mutual_infos:
                self.calc_mutual_information()
            scores = self.mutual_infos
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Return last n items (sorted are already high→low)
        sorted_items = list(scores.items())
        return sorted_items[-n:][::-1]  # Reverse to show lowest first
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Create summary DataFrame with all calculated scores.
        
        Returns:
            DataFrame with columns for each calculated metric.
        """
        data = {'feature': self.feature_names}
        
        if self.linear_correlations:
            data['linear_correlation'] = [
                self.linear_correlations.get(f, np.nan) 
                for f in self.feature_names
            ]
            data['abs_correlation'] = [
                abs(self.linear_correlations.get(f, np.nan))
                for f in self.feature_names
            ]
        
        if self.mutual_infos:
            data['mutual_information'] = [
                self.mutual_infos.get(f, np.nan)
                for f in self.feature_names
            ]
        
        # Add occupancy from contact result
        occupancies = self.contact_result.get_occupancies()
        data['occupancy'] = [
            occupancies.get(f, np.nan)
            for f in self.feature_names
        ]
        
        df = pd.DataFrame(data)
        
        # Sort by absolute correlation if available
        if 'abs_correlation' in df.columns:
            df = df.sort_values('abs_correlation', ascending=False)
        
        return df
    
    def to_csv(self, filepath: str) -> None:
        """
        Export results to CSV file.
        
        Args:
            filepath: Path to output CSV file.
        """
        df = self.to_dataframe()
        df.to_csv(filepath, index=False)
        print(f"Results saved to: {filepath}")
    
    @staticmethod
    def _write_scores_to_file(scores: Dict[str, float], filepath: Path) -> None:
        """Write per-feature scores to CSV file."""
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Feature', 'Score'])
            writer.writerows(scores.items())
    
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
