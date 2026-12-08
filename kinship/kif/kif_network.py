"""KIF-specific network analysis for conformational changes."""

from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple, Set, TYPE_CHECKING
import numpy as np
import pandas as pd

from kinship.core.interaction_network import InteractionNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.core.contact_result import ContactResult
from kinship.analysis.classification import ClassificationAnalyzer, split_by_labels
from kinship.analysis.importance_table import build_importance_table, member_tokens
from kinship.analysis.regression import RegressionAnalyzer

if TYPE_CHECKING:
    from kinship.analysis.classification import ClassificationAnalyzer
    from kinship.analysis.regression import RegressionAnalyzer

class KIFNetwork(InteractionNetwork):
    """
    Network for analyzing interactions associated with conformational changes (KIF).
    
    This class extends InteractionNetwork with the Key Interactions Finder (KIF) 
    approach for identifying molecular interactions that regulate conformational
    changes during MD simulations.
    
    Key features:
    - Associate interactions with target variables (e.g., RMSD, distances)
    - Perform statistical analysis of interaction importance
    - Support for continuous (regression) and categorical (classification) targets
    - Calculate per-residue importance scores
    
    Inherits from InteractionNetwork:
    - Network comparison and merging
    - Scoring capabilities
    
    Example:
        >>> kif = KIFNetwork("conformational_analysis")
        >>> kif.set_target_type("continuous")
        >>> for frame_interactions, rmsd in zip(trajectory_contacts, rmsd_values):
        ...     kif.add_frame_interactions(frame_interactions, rmsd)
        >>> importance = kif.calculate_importance_scores()
    """
    
    def __init__(self, name: str = "KIFNetwork", contact_analyzer_config: Dict=None):
        """
        Initialize a KIFNetwork.
        
        Args:
            name: Name identifier for this network
        """
        super().__init__(name)
        self.target_values: Optional[np.ndarray] = None
        self.target_type: Optional[str] = None  # 'continuous' or 'categorical'
        self.importance_scores: Optional[Dict[str, float]] = None
        analyzer_config = {"scoring": "sigmoid", **(contact_analyzer_config or {})}
        self.contact_analyzer = ContactAnalyzer(**analyzer_config)
        self.regression_analyzer: Optional['RegressionAnalyzer'] = None
        self.classification_analyzer: Optional['ClassificationAnalyzer'] = None

    def _clear_derived(self) -> None:
        self.importance_scores = None
        self.regression_analyzer = None
        self.classification_analyzer = None

    @classmethod
    def from_result(
        cls,
        result: ContactResult,
        target_values: Optional[np.ndarray] = None,
        name: Optional[str] = None,
    ) -> "KIFNetwork":
        """A KIF network on one trajectory result, with continuous ``target_values`` when given."""
        kif = super().from_result(result, name=name)
        if target_values is not None:
            kif.target_values = np.array(target_values)
            kif.target_type = "continuous"
        return kif

    def _add_source(self, source_id: str, result: ContactResult) -> None:
        self.add_result("trajectory", result)

    @property
    def contact_result(self) -> Optional[ContactResult]:
        """Primary trajectory result retained for compatibility."""
        return next(iter(self.results.values()), None)

    @property
    def frame_interactions(self) -> List[List[Interaction]]:
        """Derive legacy frame contact lists from the canonical observations."""
        result = self.contact_result
        if result is None:
            return []
        scores = result.canonical_scores
        if scores is None:
            return [list(result.interactions)]
        interactions = list(result.interactions)
        return [
            [
                interactions[index]
                for index, value in enumerate(row)
                if value > 0
            ]
            for row in scores.to_numpy()
        ]
    
    def add_trajectory(self, topology: str, trajectory: str,
                       target_values: np.ndarray, target_type: str = "continuous",
                       **analyze_kwargs) -> None:
        """
        Add interactions directly from a trajectory with associated target variable values."""

        options = {"include_waters": False, **analyze_kwargs}
        result = self.contact_analyzer.analyze(topology, trajectory, **options)
        self.add_result("trajectory", result, replace="trajectory" in self.results)
        self.target_values = np.asarray(target_values)
        self.target_type = target_type
        

    def add_frame_interactions(
        self, 
        frame_interactions: List[Interaction],
        target_value: Any
    ) -> None:
        """
        Add interactions from a trajectory frame with associated target value.
        
        Args:
            frame_interactions: List of interactions in this frame
            target_value: Target variable value for this frame (e.g., RMSD, state label)
        """
        existing_frames = self.frame_interactions
        existing_frames.append(list(frame_interactions))
        interactions_by_key = {
            interaction.key: interaction
            for frame in existing_frames
            for interaction in frame
        }
        interactions = list(interactions_by_key.values())
        columns = [interaction.key.to_token() for interaction in interactions]
        scores = pd.DataFrame(
            [
                [float(interaction.key in {item.key for item in frame}) for interaction in interactions]
                for frame in existing_frames
            ],
            columns=columns,
        )
        result = ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="binary",
            source_file=self.name,
            metadata={"source_id": "trajectory"},
        )
        self.add_result("trajectory", result, replace="trajectory" in self.results)

        self.target_values = (
            np.array([target_value])
            if self.target_values is None
            else np.append(self.target_values, target_value)
        )
        
        # Invalidate cached scores
        self.importance_scores = None
    
    def set_target_type(self, target_type: str) -> None:
        """
        Set the type of target variable.
        
        Args:
            target_type: Either 'continuous' (for regression) or 
                        'categorical' (for classification)
        """
        if target_type not in ['continuous', 'categorical']:
            raise ValueError("target_type must be 'continuous' or 'categorical'")
        self.target_type = target_type
    
    def calculate_interaction_frequencies(self) -> Dict[Any, float]:
        """
        Calculate the frequency of each interaction across frames.
        
        Returns:
            Dictionary mapping interaction key tuple to frequency (0-1)
        """
        if not self.frame_interactions:
            return {}
        
        interaction_counts: Dict[Any, int] = {}
        total_frames = len(self.frame_interactions)
        
        for frame_ints in self.frame_interactions:
            seen: Set[Any] = set()
            for interaction in frame_ints:
                key = interaction.key
                if key not in seen:
                    interaction_counts[key] = interaction_counts.get(key, 0) + 1
                    seen.add(key)
        
        # Convert to frequencies
        frequencies = {key: count / total_frames 
                      for key, count in interaction_counts.items()}
        
        return frequencies
    
    def calculate_importance_scores(self, method: str = "auto") -> Dict[str, float]:
        """
        Calculate importance scores for each interaction.
        
        Args:
            method: Statistical method:
                - 'auto': Use correlation for continuous, chi-square for categorical
                - 'correlation': Point-biserial correlation (continuous targets)
                - 'chisquare': Chi-square test (categorical targets)
                - 'mutual_info': Mutual information
        
        Returns:
            Dictionary mapping interaction identifier to importance score
        """
        if self.target_values is None or len(self.frame_interactions) == 0:
            raise ValueError("No frame data available for analysis")
        
        # Auto-detect method based on target type
        if method == "auto":
            if self.target_type == "categorical":
                method = "chisquare"
            else:
                method = "correlation"
        
        result = self.contact_result
        if result is None or result.scores is None:
            raise ValueError("Canonical trajectory result has no observations")

        if self.target_type == "categorical":
            scores = self._classification_importance(result, method)
        else:
            scores = self._regression_importance(result, method)
        
        self.importance_scores = scores
        return scores

    def _regression_importance(
        self, result: ContactResult, method: str
    ) -> Dict[str, float]:
        analyzer = RegressionAnalyzer(
            contact_result=result,
            target_values=np.asarray(self.target_values),
            scale_features=True,
        )
        self.regression_analyzer = analyzer
        if method == "correlation":
            values = analyzer.calc_linear_correlation()
            return {name: abs(value) for name, value in values.items()}
        if method in {"mutual_info", "mi"}:
            analyzer.calc_mutual_information()
            return dict(analyzer.mutual_infos)
        raise ValueError(f"Unknown regression method: {method}")

    def _classification_importance(
        self, result: ContactResult, method: str
    ) -> Dict[str, float]:
        split_results = split_by_labels(result, self.target_values)
        analyzer = ClassificationAnalyzer(
            results=split_results,
            class_names=list(split_results),
        )
        self.classification_analyzer = analyzer
        if method in {"chisquare", "js_distance", "js"}:
            return dict(analyzer.calc_js_distances())
        if method in {"mutual_info", "mi"}:
            analyzer.calc_mutual_information()
            return dict(analyzer.mutual_infos)
        raise ValueError(f"Unknown classification method: {method}")
    
    def get_top_interactions(self, n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top N most important interactions.
        
        Args:
            n: Number of top interactions to return
        
        Returns:
            List of (interaction_id, score) tuples, sorted by importance
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        sorted_interactions = sorted(
            self.importance_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_interactions[:n]

    def importance_table(
        self, n: Optional[int] = None, merge_overlapping: bool = True
    ) -> pd.DataFrame:
        """The ``n`` most important contacts (all with ``None``) as a ranked DataFrame.

        Each row gives the two residues (name, number, chain, part), the
        interaction type, the importance ``score``, the direction of the
        effect, and the occupancy. The direction is ``correlation``, the
        signed Pearson r between the contact's per-frame score and a
        continuous target (positive: the contact forms more as the target
        grows; the ``score`` of ``method="correlation"`` is its absolute
        value), or ``occupancy_<state>`` for each state of a categorical
        target. Scores are calculated with ``method="auto"`` if none exist yet.

        With ``merge_overlapping=True``, specific contacts that join the same
        residues through the same parts, such as an Arg–phosphate contact
        detected as both a salt bridge and a hydrogen bond, share one row:
        ``interaction_type`` reads ``"saltbridge+hbond"``, ``member_scores``
        lists both scores in that order, and the other values come from the
        best member. Van der Waals contacts are never merged, because vdW is
        recorded only in frames where the pair has no specific contact. The
        rule, and every column, is described in
        :mod:`kinship.analysis.importance_table`.

        Example:
            >>> kif.calculate_importance_scores(method="correlation")
            >>> kif.importance_table(n=20)
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        return build_importance_table(
            self.contact_result,
            self.importance_scores,
            self.target_values,
            self.target_type,
            n=n,
            merge_overlapping=merge_overlapping,
        )

    def importance_to_csv(
        self, path: str, n: Optional[int] = None, merge_overlapping: bool = True
    ) -> None:
        """Write :meth:`importance_table` to ``path``, values to four decimal places."""
        table = self.importance_table(n=n, merge_overlapping=merge_overlapping)
        table.to_csv(path, index=False, float_format="%.4f")

    def calculate_residue_importance(self) -> Dict[str, float]:
        """
        Calculate per-residue importance by summing interaction scores.
        
        Returns:
            Dictionary mapping residue identifier to importance score
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()
        
        residue_scores: Dict[str, float] = {}
        # Importance is keyed by interaction token; each endpoint is NAME-NUM-CHAIN.
        interactions = self.contact_result.interaction_index if self.contact_result else {}
        for int_id, score in self.importance_scores.items():
            interaction = interactions.get(int_id)
            if interaction is None:
                continue
            for endpoint in (interaction.endpoint1, interaction.endpoint2):
                residue = endpoint.node_id()
                residue_scores[residue] = residue_scores.get(residue, 0.0) + score

        return residue_scores
    
    def get_n_frames(self) -> int:
        """Get number of trajectory frames."""
        return len(self.frame_interactions)
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform KIF importance analysis on the network.
        
        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - interaction_importance: Importance scores for interactions
            - residue_importance: Importance scores for residues
            - top_interactions: Top N most important interactions
        """
        # Get base analysis
        results = super().analyze()
        
        # Calculate importance if we have frame data
        if self.frame_interactions and self.target_values is not None:
            if self.importance_scores is None:
                self.calculate_importance_scores()
            
            frequencies = self.calculate_interaction_frequencies()
            residue_importance = self.calculate_residue_importance()
            top_interactions = self.get_top_interactions(n=20)
            
            results.update({
                'num_frames': len(self.frame_interactions),
                'num_unique_interactions': len(frequencies),
                'target_type': self.target_type,
                'interaction_importance': self.importance_scores,
                'residue_importance': residue_importance,
                'top_interactions': top_interactions,
                'interaction_frequencies': frequencies,
            })
        
        return results
    
    def visualize(
        self,
        output_path: str,
        top_n: int = 20,
        *,
        merge_overlapping: bool = True,
        color_by_type: bool = True,
        ligand_color_by: str = "type",
    ) -> List[Path]:
        """Write the ``top_n`` most important contacts as dashes and residue spheres.

        ``top_n`` counts the rows of :meth:`importance_table` with the same
        ``merge_overlapping``, and every contact of those rows is drawn as its
        own dash. With merging, the top 20 rows can therefore draw more than
        20 dashes: a salt bridge and hydrogen bond sharing a row are both
        drawn, so the script shows the same contacts as the table.

        ``foo.pml`` writes ``visualization/foo_kif_importance_{interactions,residues}.pml``.
        Residue spheres show residue importance.
        """
        if self.importance_scores is None:
            self.calculate_importance_scores()

        table = self.importance_table(n=top_n, merge_overlapping=merge_overlapping)
        top_scores = {token: self.importance_scores[token] for token in member_tokens(table)}
        from kinship.visualization.pymol_export import (
            residue_scores_from_interactions,
            write_dual_pymol,
        )

        selected = [
            interaction
            for interaction in self.interactions
            if interaction.key.to_token() in top_scores
            or interaction.to_string() in top_scores
        ]
        residue_importance = self.calculate_residue_importance()
        residue_scores = {}
        for interaction in selected:
            for endpoint in (interaction.endpoint1, interaction.endpoint2):
                score = residue_importance.get(endpoint.node_id())
                if score is not None:
                    residue_scores[endpoint] = max(
                        residue_scores.get(endpoint, score), score
                    )
        return write_dual_pymol(
            output_path,
            interactions=selected,
            scores=top_scores,
            residue_scores=residue_scores
            or residue_scores_from_interactions(selected, top_scores),
            color_by_type=color_by_type,
            score_name="kif_importance",
            ligand_color_by=ligand_color_by,
        )
    
    def __repr__(self) -> str:
        """String representation of the network."""
        return (f"KIFNetwork(name='{self.name}', "
                f"frames={len(self.frame_interactions)}, "
                f"interactions={len(self.interactions)})")
