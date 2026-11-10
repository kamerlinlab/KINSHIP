"""
Tests for classification analysis module.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile

from kinship.analysis.classification import ClassificationAnalyzer, analyze_classification
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import Endpoint


def create_mock_contact_result(
    n_frames: int, 
    n_contacts: int, 
    seed: int = 42,
    score_multiplier: float = 1.0,
    score_offset: float = 0.0,
) -> ContactResult:
    """Create a mock ContactResult for testing."""
    # Create mock interactions
    interactions = []
    for i in range(n_contacts):
        interaction = Interaction(
                          Endpoint.from_residue('ALA', i + 1, part='mc'),
                          Endpoint.from_residue('GLY', i + 10, part='mc'),
                          InteractionType.HBOND,
                          distance=3.0,
                      )
        interactions.append(interaction)
    
    # Create scores DataFrame
    columns = [i.to_string() for i in interactions]
    np.random.seed(seed)
    scores_data = np.random.rand(n_frames, n_contacts) * score_multiplier + score_offset
    scores = pd.DataFrame(scores_data, columns=columns)
    
    return ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type="sigmoid",
        source_file="test.pdb",
        metadata={"test": True}
    )


def create_differentiating_results() -> tuple:
    """
    Create two ContactResults with known differentiating contacts.
    
    Returns:
        Tuple of (class1_result, class2_result, differentiating_contact_indices)
    """
    n_frames = 100
    n_contacts = 5
    
    # Create interactions
    interactions = []
    for i in range(n_contacts):
        interaction = Interaction(
                          Endpoint.from_residue('ALA', i + 1, part='mc'),
                          Endpoint.from_residue('GLY', i + 10, part='mc'),
                          InteractionType.HBOND,
                          distance=3.0,
                      )
        interactions.append(interaction)
    
    columns = [i.to_string() for i in interactions]
    
    # Create class 1 scores
    np.random.seed(42)
    scores1 = np.zeros((n_frames, n_contacts))
    scores1[:, 0] = np.random.uniform(0.8, 1.0, n_frames)  # High in class 1
    scores1[:, 1] = np.random.uniform(0.0, 0.2, n_frames)  # Low in class 1
    scores1[:, 2] = np.random.uniform(0.4, 0.6, n_frames)  # Similar in both
    scores1[:, 3] = np.random.uniform(0.3, 0.7, n_frames)  # Similar in both
    scores1[:, 4] = np.random.uniform(0.2, 0.8, n_frames)  # Similar in both
    
    # Create class 2 scores (opposite pattern for contacts 0 and 1)
    np.random.seed(43)
    scores2 = np.zeros((n_frames, n_contacts))
    scores2[:, 0] = np.random.uniform(0.0, 0.2, n_frames)  # Low in class 2
    scores2[:, 1] = np.random.uniform(0.8, 1.0, n_frames)  # High in class 2
    scores2[:, 2] = np.random.uniform(0.4, 0.6, n_frames)  # Similar in both
    scores2[:, 3] = np.random.uniform(0.3, 0.7, n_frames)  # Similar in both
    scores2[:, 4] = np.random.uniform(0.2, 0.8, n_frames)  # Similar in both
    
    result1 = ContactResult(
        interactions=interactions.copy(),
        scores=pd.DataFrame(scores1, columns=columns),
        scoring_type="sigmoid",
        source_file="class1.pdb"
    )
    
    result2 = ContactResult(
        interactions=interactions.copy(),
        scores=pd.DataFrame(scores2, columns=columns),
        scoring_type="sigmoid",
        source_file="class2.pdb"
    )
    
    return result1, result2, [0, 1]  # Contacts 0 and 1 should differentiate


class TestClassificationAnalyzerInit:
    """Tests for ClassificationAnalyzer initialization."""
    
    def test_init_basic(self):
        """Test basic initialization."""
        result1 = create_mock_contact_result(100, 10, seed=42)
        result2 = create_mock_contact_result(100, 10, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"ClassA": result1, "ClassB": result2},
            class_names=["ClassA", "ClassB"]
        )
        
        assert len(classifier.feature_names) == 10
        assert len(classifier.class_names) == 2
    
    def test_init_wrong_class_count_error(self):
        """Test error when not exactly 2 classes."""
        result1 = create_mock_contact_result(100, 5)
        
        with pytest.raises(ValueError, match="exactly 2 classes"):
            ClassificationAnalyzer(
                results={"A": result1},
                class_names=["A"]
            )
    
    def test_init_missing_class_error(self):
        """Test error when class not in results."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5)
        
        with pytest.raises(ValueError, match="not found in results"):
            ClassificationAnalyzer(
                results={"A": result1, "B": result2},
                class_names=["A", "C"]  # C not in results
            )
    
    def test_init_no_scores_error(self):
        """Test error when ContactResult has no scores."""
        result1 = ContactResult(interactions=[], scores=None)
        result2 = create_mock_contact_result(100, 5)
        
        with pytest.raises(ValueError, match="must have scores"):
            ClassificationAnalyzer(
                results={"A": result1, "B": result2},
                class_names=["A", "B"]
            )
    
    def test_init_different_contacts(self):
        """Test handling of different contacts in each class."""
        # Create results with different contact counts
        result1 = create_mock_contact_result(100, 5, seed=42)
        result2 = create_mock_contact_result(100, 8, seed=43)  # More contacts
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        
        # Should have union of all contacts
        assert len(classifier.feature_names) == 8


class TestJSDistance:
    """Tests for Jensen-Shannon distance calculation."""
    
    def test_calc_js_distances_basic(self):
        """Test basic JS distance calculation."""
        result1 = create_mock_contact_result(100, 10, seed=42)
        result2 = create_mock_contact_result(100, 10, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        js = classifier.calc_js_distances()
        
        assert isinstance(js, dict)
        assert len(js) == 10
        
        # JS distances should be in [0, 1]
        for dist in js.values():
            assert 0 <= dist <= 1
    
    def test_calc_js_distances_sorted(self):
        """Test that JS distances are sorted descending."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        js = classifier.calc_js_distances()
        
        js_values = list(js.values())
        assert js_values == sorted(js_values, reverse=True)
    
    def test_calc_js_distances_differentiating(self):
        """Test that differentiating contacts have higher JS distance."""
        result1, result2, diff_indices = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        js = classifier.calc_js_distances()
        
        # Top 2 JS distances should correspond to contacts 0 and 1
        top_2 = list(js.values())[:2]
        bottom_3 = list(js.values())[2:]
        
        # Differentiating contacts should have higher JS
        assert min(top_2) > max(bottom_3)

    def test_calc_js_distances_constant_in_one_class(self):
        """A contact constant within a class is a spike, not a flat distribution."""
        interactions = [
            Interaction(
                Endpoint.from_residue('ALA', i + 1, part='mc'),
                Endpoint.from_residue('GLY', i + 10, part='mc'),
                InteractionType.HBOND,
                distance=3.0,
            )
            for i in range(3)
        ]
        columns = [i.to_string() for i in interactions]
        rng = np.random.default_rng(0)
        n = 200
        # 0: never forms in A, always fully formed in B
        # 1: never forms in A, forms in B
        # 2: never forms in A, forms in 10% of B frames
        scores_a = np.zeros((n, 3))
        scores_b = np.column_stack([
            np.ones(n),
            rng.uniform(0.6, 1.0, n),
            np.r_[np.zeros(n - n // 10), rng.uniform(0.5, 1.0, n // 10)],
        ])

        def result(scores):
            return ContactResult(
                interactions=interactions,
                scores=pd.DataFrame(scores, columns=columns),
                scoring_type="sigmoid",
                source_file="test.pdb",
            )

        js = ClassificationAnalyzer(
            results={"A": result(scores_a), "B": result(scores_b)},
            class_names=["A", "B"],
        ).calc_js_distances()

        always, forms, rare = (i.key.to_token() for i in interactions)
        assert js[always] == pytest.approx(1.0, abs=1e-3)
        assert js[forms] == pytest.approx(1.0, abs=1e-3)
        assert js[rare] < 0.5

    def test_calc_js_distances_save(self):
        """Test saving JS distance results."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            classifier = ClassificationAnalyzer(
                results={"A": result1, "B": result2},
                class_names=["A", "B"],
                out_dir=tmpdir
            )
            classifier.calc_js_distances(save_result=True)
            
            out_file = Path(tmpdir) / "Jensen_Shannon_Per_Feature_Scores.csv"
            assert out_file.exists()


class TestMutualInformation:
    """Tests for mutual information calculation."""
    
    def test_calc_mutual_info_basic(self):
        """Test basic MI calculation."""
        result1 = create_mock_contact_result(100, 10, seed=42)
        result2 = create_mock_contact_result(100, 10, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        mi = classifier.calc_mutual_information()
        
        assert isinstance(mi, dict)
        assert len(mi) == 10
        
        # MI should be non-negative
        for m in mi.values():
            assert m >= -0.1  # Allow small numerical noise
    
    def test_calc_mutual_info_sorted(self):
        """Test that MI scores are sorted descending."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        mi = classifier.calc_mutual_information()
        
        mi_values = list(mi.values())
        assert mi_values == sorted(mi_values, reverse=True)
    
    def test_calc_mutual_info_save(self):
        """Test saving MI results."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            classifier = ClassificationAnalyzer(
                results={"A": result1, "B": result2},
                class_names=["A", "B"],
                out_dir=tmpdir
            )
            classifier.calc_mutual_information(save_result=True)
            
            out_file = Path(tmpdir) / "Mutual_Information_Per_Feature_Scores.csv"
            assert out_file.exists()


class TestGetTopInteractions:
    """Tests for getting top/bottom interactions."""
    
    def test_get_top_interactions_js(self):
        """Test getting top interactions by JS distance."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        top_3 = classifier.get_top_interactions(n=3, method="js_distance")
        
        assert len(top_3) == 3
        assert all(isinstance(t, tuple) for t in top_3)
    
    def test_get_top_interactions_mi(self):
        """Test getting top interactions by MI."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        top_3 = classifier.get_top_interactions(n=3, method="mutual_info")
        
        assert len(top_3) == 3
    
    def test_get_bottom_interactions(self):
        """Test getting bottom interactions."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        classifier.calc_js_distances()
        bottom_2 = classifier.get_bottom_interactions(n=2, method="js_distance")
        
        assert len(bottom_2) == 2
        # Bottom interactions should have low JS distance
        for name, score in bottom_2:
            assert score < 0.5
    
    def test_get_top_invalid_method(self):
        """Test error on invalid method."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        
        with pytest.raises(ValueError, match="Unknown method"):
            classifier.get_top_interactions(n=5, method="invalid")


class TestClassStatistics:
    """Tests for per-class statistics."""
    
    def test_get_class_statistics(self):
        """Test getting per-class statistics for a feature."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        
        feature = classifier.feature_names[0]
        stats = classifier.get_class_statistics(feature)
        
        assert "A" in stats
        assert "B" in stats
        
        for class_stats in stats.values():
            assert "mean" in class_stats
            assert "std" in class_stats
            assert "occupancy" in class_stats


class TestToDataframe:
    """Tests for DataFrame export."""
    
    def test_to_dataframe_basic(self):
        """Test basic DataFrame export."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        classifier.calc_js_distances()
        
        df = classifier.to_dataframe()
        
        assert isinstance(df, pd.DataFrame)
        assert 'feature' in df.columns
        assert 'js_distance' in df.columns
        assert 'occupancy_A' in df.columns
        assert 'occupancy_B' in df.columns
        assert len(df) == 5
    
    def test_to_dataframe_with_both_methods(self):
        """Test DataFrame with both JS and MI."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        classifier.calc_js_distances()
        classifier.calc_mutual_information()
        
        df = classifier.to_dataframe()
        
        assert 'js_distance' in df.columns
        assert 'mutual_information' in df.columns


class TestToCsv:
    """Tests for CSV export."""
    
    def test_to_csv(self):
        """Test CSV export."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        classifier.calc_js_distances()
        
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            classifier.to_csv(f.name)
            
            df = pd.read_csv(f.name)
            assert len(df) == 5
            assert 'feature' in df.columns


class TestAnalyzeClassificationFunction:
    """Tests for the convenience function."""
    
    def test_analyze_classification_default(self):
        """Test analyze_classification with default methods."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        classifier = analyze_classification(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        
        assert len(classifier.js_distances) == 5
        assert len(classifier.mutual_infos) == 5
    
    def test_analyze_classification_single_method(self):
        """Test with single method."""
        result1 = create_mock_contact_result(100, 5)
        result2 = create_mock_contact_result(100, 5, seed=43)
        
        classifier = analyze_classification(
            results={"A": result1, "B": result2},
            class_names=["A", "B"],
            methods=["js_distance"]
        )
        
        assert len(classifier.js_distances) == 5
        assert len(classifier.mutual_infos) == 0


class TestSummarize:
    """Tests for summary printing."""
    
    def test_summarize_runs(self, capsys):
        """Test that summarize produces output."""
        result1, result2, _ = create_differentiating_results()
        
        classifier = ClassificationAnalyzer(
            results={"A": result1, "B": result2},
            class_names=["A", "B"]
        )
        classifier.calc_js_distances()
        classifier.calc_mutual_information()
        classifier.summarize()
        
        captured = capsys.readouterr()
        assert "Classification Analysis Summary" in captured.out
        assert "Top 5 by Jensen-Shannon Distance" in captured.out
        assert "Top 5 by Mutual Information" in captured.out
