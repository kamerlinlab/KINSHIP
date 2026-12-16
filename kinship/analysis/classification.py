"""
Classification analysis for KINSHIP.

Provides statistical analysis to identify interactions that best differentiate
between two conformational states or classes (e.g., CYM vs CSP forms).

This module implements the statistical metrics from KIF's ClassificationStatModel:
- Jensen-Shannon (JS) distance between class distributions
- Mutual information for classification

The analysis works with multiple ContactResult objects, one per class.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import csv

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import KernelDensity

from kinship.analysis.base_analyzer import BaseScoringAnalyzer


@dataclass
class ClassificationAnalyzer(BaseScoringAnalyzer):
    """
    Statistical classification analysis between two conformational states.
    
    Identifies which molecular interactions best differentiate between
    two classes (e.g., different protonation states, ligand-bound vs apo).
    
    Implements KIF's statistical metrics:
    - Jensen-Shannon (JS) distance: Measures divergence between probability
      distributions of contact scores for each class
    - Mutual information: Measures how much knowing the contact score tells
      you about which class the frame belongs to
    
    Attributes:
        results: Dictionary mapping class names to ContactResult objects.
        class_names: List of two class names (e.g., ["CYM", "CSP"]).
        feature_names: List of contact/feature names.
        js_distances: Dict of feature→JS distance (after calculation).
        mutual_infos: Dict of feature→mutual info (after calculation).
    
    Example:
        >>> from kinship.contacts import ContactAnalyzer
        >>> from kinship.analysis import ClassificationAnalyzer
        >>> 
        >>> # Analyze contacts for each class
        >>> analyzer = ContactAnalyzer(scoring="sigmoid")
        >>> cym_result = analyzer.analyze("cym.gro", "cym.xtc")
        >>> csp_result = analyzer.analyze("csp.gro", "csp.xtc")
        >>> 
        >>> # Classification analysis
        >>> classifier = ClassificationAnalyzer(
        ...     results={"CYM": cym_result, "CSP": csp_result},
        ...     class_names=["CYM", "CSP"]
        ... )
        >>> js = classifier.calc_js_distances()
        >>> top_10 = classifier.get_top_interactions(n=10, method="js_distance")
    """
    
    # Required inputs (use None defaults to satisfy dataclass field ordering)
    results: Optional[Dict[str, "ContactResult"]] = None
    class_names: List[str] = field(default_factory=list)
    score_channel: Optional[str] = None
    
    # Generated during initialization
    _combined_df: pd.DataFrame = field(init=False)
    _scaled_df: pd.DataFrame = field(init=False)
    
    # Results (populated by calculation methods)
    js_distances: Dict[str, float] = field(default_factory=dict)
    kdes: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    x_values: np.ndarray = field(init=False)
    
    def __post_init__(self):
        """Validate inputs and prepare combined feature matrix."""
        # Validate results is provided
        if self.results is None:
            raise TypeError(
                "ClassificationAnalyzer requires 'results' parameter. "
                "Pass a dict mapping class names to ContactResult objects."
            )
        
        # Validate we have exactly 2 classes
        if len(self.class_names) != 2:
            raise ValueError(
                f"ClassificationAnalyzer requires exactly 2 classes, "
                f"got {len(self.class_names)}: {self.class_names}"
            )
        
        # Validate all class names have corresponding results
        for class_name in self.class_names:
            if class_name not in self.results:
                raise ValueError(
                    f"Class '{class_name}' not found in results. "
                    f"Available classes: {list(self.results.keys())}"
                )
        
        # Validate each result has scores
        for class_name, result in self.results.items():
            if result.get_score_channel(self.score_channel) is None:
                raise ValueError(
                    f"ContactResult for class '{class_name}' must have scores for the requested channel. "
                    "Ensure you analyzed a trajectory with multiple frames."
                )
        
        # Combine results into unified DataFrame
        self._combined_df = self._combine_results()
        self.feature_names = [col for col in self._combined_df.columns if col != "Target"]
        
        # Scale features if requested
        if self.scale_features:
            scaled_features = self._scale_features()
            self._scaled_df = scaled_features.assign(
                Target=self._combined_df["Target"].to_numpy()
            )
        else:
            self._scaled_df = self._combined_df.copy()
        
        # Initialize x_values for KDE
        self.x_values = np.array([])
        
        # Call parent __post_init__ to set up output directory
        super().__post_init__()
        
        print(f"Classification analysis prepared:")
        print(f"  Classes: {self.class_names}")
        print(
            "  Frames per class: "
            f"{[len(self.results[c].get_score_channel(self.score_channel)) for c in self.class_names]}"
        )
        print(f"  Total features: {len(self.feature_names)}")

    
    def _combine_results(self) -> pd.DataFrame:
        """
        Combine ContactResults from different classes into a single DataFrame.
        
        Handles contacts that appear in one class but not another by using
        the union of all contacts and filling missing values with 0.
        
        Returns:
            DataFrame with all features and a "Target" column for class labels.
        """
        # Get all unique feature names across all results
        all_features = set()
        for result in self.results.values():
            all_features.update(result.get_score_channel(self.score_channel).columns)
        all_features = sorted(list(all_features))
        
        # Combine data from each class
        dfs = []
        for class_name in self.class_names:
            result = self.results[class_name]
            df = result.get_score_channel(self.score_channel).copy()
            
            # Add missing columns with zeros
            for feature in all_features:
                if feature not in df.columns:
                    df[feature] = 0.0
            
            # Reorder columns to match
            df = df[all_features]
            
            # Add target column
            df["Target"] = class_name
            dfs.append(df)
        
        combined = pd.concat(dfs, ignore_index=True)
        
        # Move Target to first column
        cols = ["Target"] + [c for c in combined.columns if c != "Target"]
        combined = combined[cols]
        
        return combined
    
    def _get_raw_features(self) -> pd.DataFrame:
        """Get the raw (unscaled) feature DataFrame."""
        return self._combined_df.drop("Target", axis=1)
    
    def _get_data_for_mutual_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and labels for mutual information calculation."""
        features_df = self._scaled_df.drop("Target", axis=1)
        features_array = features_df.to_numpy()
        
        # Encode class labels as integers
        label_map = {name: i for i, name in enumerate(self.class_names)}
        labels = self._scaled_df["Target"].map(label_map).to_numpy()
        
        return features_array, labels
    
    def _compute_mutual_info(
        self, 
        features_array: np.ndarray, 
        labels_or_target: np.ndarray
    ) -> np.ndarray:
        """Compute mutual information using mutual_info_classif."""
        return mutual_info_classif(features_array, labels_or_target)
    
    def _get_score_dict(self, method: str) -> Dict[str, float]:
        """Get the score dictionary for a given method."""
        if method in ("js_distance", "js"):
            return self.js_distances
        elif method in ("mutual_info", "mi"):
            return self.mutual_infos
        else:
            raise ValueError(f"Unknown method: {method}. Use 'js_distance' or 'mutual_info'")
    
    def _get_default_method(self) -> str:
        """Get the default scoring method for ClassificationAnalyzer."""
        return "js_distance"
    
    def _add_extra_columns_to_dataframe(self, data: Dict[str, List]) -> None:
        """Add JS distance and per-class occupancy columns."""
        if self.js_distances:
            data['js_distance'] = [
                self.js_distances.get(f, np.nan) 
                for f in self.feature_names
            ]
        
        # Add per-class occupancies
        for class_name in self.class_names:
            class_data = self._combined_df[self._combined_df["Target"] == class_name]
            occupancies = []
            for f in self.feature_names:
                if f in class_data.columns:
                    occ = (class_data[f] > 0).mean()
                else:
                    occ = 0.0
                occupancies.append(occ)
            data[f'occupancy_{class_name}'] = occupancies
    
    def _get_sort_column(self, df: pd.DataFrame) -> Optional[str]:
        """Sort by JS distance if available, otherwise mutual information."""
        if 'js_distance' in df.columns:
            return 'js_distance'
        return super()._get_sort_column(df)
    

    def _gen_kdes(
        self, 
        input_features: pd.DataFrame, 
        kde_bandwidth: float = 0.02
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Generate kernel density estimations for each feature for a single class.
        
        Args:
            input_features: DataFrame with features for one class only.
            kde_bandwidth: Bandwidth for KDE (features should be scaled to [0,1]).
        
        Returns:
            Tuple of (x_values, kdes_dict) where kdes_dict maps feature→probabilities.
        """
        x_values = np.arange(0.0, 1.0, kde_bandwidth).reshape(-1, 1)
        kdes = {}
        
        for feature in self.feature_names:
            if feature not in input_features.columns:
                # Feature not in this class - use uniform distribution
                kdes[feature] = np.ones(len(x_values)) / len(x_values)
                continue
            
            # A feature constant within this class (e.g. a contact that never
            # forms in it) still gets a KDE: a spike at that value, as in KIF.
            feature_values = input_features[feature].to_numpy().reshape(-1, 1)

            model = KernelDensity(bandwidth=kde_bandwidth, kernel="gaussian")
            model.fit(feature_values)
            
            probabilities = np.exp(model.score_samples(x_values))
            kdes[feature] = probabilities
        
        return x_values.flatten(), kdes
    
    def calc_js_distances(
        self, 
        kde_bandwidth: float = 0.02, 
        save_result: bool = False
    ) -> Dict[str, float]:
        """
        Calculate Jensen-Shannon distance between class distributions for each feature.
        
        JS distance measures how different the probability distributions of a 
        contact score are between the two classes. Higher values indicate the
        contact better differentiates the classes.
        
        Args:
            kde_bandwidth: Bandwidth for kernel density estimation.
                          Features are scaled to [0,1], so 0.02 works well.
            save_result: If True and out_dir is set, save to CSV file.
        
        Returns:
            Dictionary mapping feature names to JS distances (0-1),
            sorted by value (highest first).
        """
        # Generate KDEs for each class
        for class_name in self.class_names:
            class_data = self._scaled_df[self._scaled_df["Target"] == class_name]
            class_features = class_data.drop("Target", axis=1)
            
            self.x_values, self.kdes[class_name] = self._gen_kdes(
                class_features, 
                kde_bandwidth=kde_bandwidth
            )
        
        # Calculate JS distance for each feature
        js_distances = {}
        for feature in self.feature_names:
            distrib_1 = self.kdes[self.class_names[0]][feature]
            distrib_2 = self.kdes[self.class_names[1]][feature]
            
            # Normalize distributions to sum to 1 (required for JS)
            distrib_1 = distrib_1 / distrib_1.sum() if distrib_1.sum() > 0 else distrib_1
            distrib_2 = distrib_2 / distrib_2.sum() if distrib_2.sum() > 0 else distrib_2
            
            js_dist = np.around(jensenshannon(distrib_1, distrib_2, base=2), 5)
            
            # Handle NaN (can occur with empty distributions)
            if np.isnan(js_dist):
                js_dist = 0.0
            
            js_distances[feature] = float(js_dist)
        
        # Sort by JS distance (highest first)
        self.js_distances = dict(
            sorted(js_distances.items(), key=lambda x: x[1], reverse=True)
        )
        
        print("Jensen-Shannon distances calculated.")
        
        if save_result and self.out_dir:
            out_file = Path(self.out_dir) / "Jensen_Shannon_Per_Feature_Scores.csv"
            self._write_scores_to_file(self.js_distances, out_file)
            print(f"Results saved to: {out_file}")
        
        return self.js_distances
    
    def get_class_statistics(self, feature: str) -> Dict[str, Dict[str, float]]:
        """
        Get per-class statistics for a specific feature.
        
        Useful for understanding how a differentiating contact behaves
        in each class.
        
        Args:
            feature: Name of the feature/contact.
        
        Returns:
            Dict with class names as keys and stats dict as values.
        """
        stats = {}
        for class_name in self.class_names:
            class_data = self._combined_df[self._combined_df["Target"] == class_name]
            if feature in class_data.columns:
                values = class_data[feature]
                stats[class_name] = {
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "occupancy": float((values > 0).mean()),
                }
            else:
                stats[class_name] = {
                    "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "occupancy": 0.0
                }
        return stats
    
    def summarize(self) -> None:
        """Print a summary of the analysis."""
        print("\n" + "=" * 60)
        print("Classification Analysis Summary")
        print("=" * 60)
        print(f"Classes: {self.class_names[0]} vs {self.class_names[1]}")
        print(
            f"Frames per class: {self.class_names[0]}="
            f"{len(self.results[self.class_names[0]].get_score_channel(self.score_channel))}, "
            f"{self.class_names[1]}="
            f"{len(self.results[self.class_names[1]].get_score_channel(self.score_channel))}"
        )
        print(f"Total features: {len(self.feature_names)}")
        
        if self.js_distances:
            print("\nTop 5 by Jensen-Shannon Distance:")
            for name, score in self.get_top_interactions(5, "js_distance"):
                stats = self.get_class_statistics(name)
                print(f"  {name}: JS={score:.4f}")
                for cls in self.class_names:
                    print(f"    {cls}: mean={stats[cls]['mean']:.3f}, occ={stats[cls]['occupancy']:.2%}")
        
        if self.mutual_infos:
            print("\nTop 5 by Mutual Information:")
            for name, score in self.get_top_interactions(5, "mutual_info"):
                print(f"  {name}: MI={score:.4f}")
        
        print("=" * 60 + "\n")



def split_by_labels(result: "ContactResult", labels) -> Dict[str, "ContactResult"]:
    """One result per state from per-frame state labels, for ``ClassificationAnalyzer``.

    ``labels`` has one value per analyzed frame and exactly two distinct
    values. Keys are the labels as strings, in order of first appearance.
    """
    from kinship.core.contact_result import ContactResult

    labels = np.asarray(labels)
    if result.scores is None or len(labels) != len(result.scores):
        frames = 0 if result.scores is None else len(result.scores)
        raise ValueError(f"Number of frames ({frames}) does not match target values ({len(labels)})")
    states = list(dict.fromkeys(labels.tolist()))
    if len(states) != 2:
        raise ValueError("Classification importance requires exactly two classes")
    return {
        str(state): ContactResult(
            interactions=list(result.interactions),
            scores=result.scores.loc[labels == state].reset_index(drop=True),
            scoring_type=result.scoring_type,
            source_file=result.source_file,
            metadata=dict(result.metadata),
        )
        for state in states
    }


def analyze_classification(
    results: Dict[str, "ContactResult"],
    class_names: List[str],
    methods: List[str] = None,
    out_dir: str = "",
) -> ClassificationAnalyzer:
    """
    Convenience function to perform classification analysis.
    
    Args:
        results: Dict mapping class names to ContactResult objects.
        class_names: List of two class names to compare.
        methods: List of methods to run. Default is ["js_distance", "mutual_info"].
        out_dir: Optional directory for saving results.
    
    Returns:
        ClassificationAnalyzer with calculated scores.
        
    Example:
        >>> classifier = analyze_classification(
        ...     results={"CYM": cym_result, "CSP": csp_result},
        ...     class_names=["CYM", "CSP"]
        ... )
        >>> print(classifier.get_top_interactions(10))
    """
    if methods is None:
        methods = ["js_distance", "mutual_info"]
    
    classifier = ClassificationAnalyzer(
        results=results,
        class_names=class_names,
        out_dir=out_dir,
    )
    
    if "js_distance" in methods or "js" in methods:
        classifier.calc_js_distances(save_result=bool(out_dir))
    
    if "mutual_info" in methods or "mi" in methods:
        classifier.calc_mutual_information(save_result=bool(out_dir))
    
    return classifier
