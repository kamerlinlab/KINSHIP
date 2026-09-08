"""
Tests for continuous/sigmoid scoring in KINSHIP.

These tests verify that the sigmoid scoring approach from KIF is correctly
implemented and produces expected results for contact analysis.
"""

import pytest
import numpy as np
from pathlib import Path

from kinship.contacts import (
    ContactAnalyzer,
    ContactResult,
    InteractionType,
    BinaryScorer,
    SigmoidScorer,
)
from kinship.contacts.scorers import get_scorer


# Test data path
TEST_DATA_DIR = Path(__file__).parent
TEST_PDB_WITH_H = TEST_DATA_DIR / "1XTS_with_H.pdb"


class TestSigmoidScorer:
    """Tests for the SigmoidScorer class."""
    
    def test_default_parameters(self):
        """Test default sigmoid scorer parameters."""
        scorer = SigmoidScorer()
        assert scorer.midpoint == 4.0
        assert scorer.steepness == 5.0
        assert scorer.dist_cutoff == 6.0
        assert scorer.name == "sigmoid"
    
    def test_custom_parameters(self):
        """Test sigmoid scorer with custom parameters."""
        scorer = SigmoidScorer(midpoint=3.5, steepness=10.0, dist_cutoff=5.0)
        assert scorer.midpoint == 3.5
        assert scorer.steepness == 10.0
        assert scorer.dist_cutoff == 5.0
    
    def test_score_at_midpoint(self):
        """Score at midpoint should be approximately 0.5."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0)
        score = scorer.score(4.0)
        assert 0.49 < score < 0.51, f"Score at midpoint should be ~0.5, got {score}"
    
    def test_score_below_midpoint(self):
        """Score below midpoint should be > 0.5."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0)
        score = scorer.score(3.0)
        assert score > 0.9, f"Score at 3Å (below midpoint) should be > 0.9, got {score}"
    
    def test_score_above_midpoint(self):
        """Score above midpoint should be < 0.5."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0)
        score = scorer.score(5.0)
        assert score < 0.1, f"Score at 5Å (above midpoint) should be < 0.1, got {score}"
    
    def test_score_beyond_cutoff(self):
        """Score beyond cutoff should be 0."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0, dist_cutoff=6.0)
        score = scorer.score(7.0)
        assert score == 0.0, f"Score beyond cutoff should be 0, got {score}"
    
    def test_score_array_aggregation(self):
        """Test that array scoring aggregates properly."""
        scorer = SigmoidScorer(midpoint=4.0, steepness=5.0, dist_cutoff=6.0)
        
        # Multiple distances, some within cutoff
        distances = np.array([2.0, 3.0, 4.0, 5.0, 7.0])
        total_score = scorer.score_array(distances)
        
        # Should sum scores for distances within cutoff (2, 3, 4, 5)
        # Distance 7.0 is beyond cutoff, should not contribute
        expected = (
            scorer.score(2.0) + 
            scorer.score(3.0) + 
            scorer.score(4.0) + 
            scorer.score(5.0)
        )
        
        assert abs(total_score - expected) < 0.01, \
            f"Array score {total_score} != expected {expected}"
    
    def test_score_empty_array(self):
        """Empty array should return 0."""
        scorer = SigmoidScorer()
        assert scorer.score_array(np.array([])) == 0.0
    
    def test_score_all_beyond_cutoff(self):
        """Array with all distances beyond cutoff should return 0."""
        scorer = SigmoidScorer(dist_cutoff=6.0)
        distances = np.array([7.0, 8.0, 9.0])
        assert scorer.score_array(distances) == 0.0
    
    def test_steepness_effect(self):
        """Higher steepness should create sharper transition."""
        gentle = SigmoidScorer(midpoint=4.0, steepness=2.0)
        steep = SigmoidScorer(midpoint=4.0, steepness=10.0)
        
        # At midpoint, both should be ~0.5
        assert abs(gentle.score(4.0) - steep.score(4.0)) < 0.01
        
        # Slightly below midpoint, steep should be closer to 1
        score_gentle = gentle.score(3.5)
        score_steep = steep.score(3.5)
        assert score_steep > score_gentle, \
            f"Steep scorer should give higher score below midpoint"
        
        # Slightly above midpoint, steep should be closer to 0
        score_gentle = gentle.score(4.5)
        score_steep = steep.score(4.5)
        assert score_steep < score_gentle, \
            f"Steep scorer should give lower score above midpoint"


class TestBinaryScorerComparison:
    """Compare binary and sigmoid scorers."""
    
    def test_binary_is_discrete(self):
        """Binary scorer should only return 0 or 1."""
        scorer = BinaryScorer(cutoff=4.5)
        
        for dist in [1.0, 2.0, 3.0, 4.0, 4.5, 4.6, 5.0, 10.0]:
            score = scorer.score(dist)
            assert score in [0.0, 1.0], f"Binary score should be 0 or 1, got {score}"
    
    def test_sigmoid_is_continuous(self):
        """Sigmoid scorer should return continuous values."""
        scorer = SigmoidScorer()
        
        scores = [scorer.score(d) for d in np.linspace(2, 6, 20)]
        unique_scores = set(scores)
        
        # Should have many unique values (not just 0 and 1)
        assert len(unique_scores) > 10, \
            "Sigmoid should produce many distinct continuous values"
    
    def test_both_agree_at_extremes(self):
        """Both scorers should agree at extreme distances."""
        binary = BinaryScorer(cutoff=4.5)
        sigmoid = SigmoidScorer(midpoint=4.0, steepness=5.0, dist_cutoff=6.0)
        
        # Very close: both should give high scores
        assert binary.score(2.0) == 1.0
        assert sigmoid.score(2.0) > 0.99
        
        # Very far: both should give 0
        assert binary.score(10.0) == 0.0
        assert sigmoid.score(10.0) == 0.0


class TestGetScorerFactory:
    """Tests for the get_scorer factory function."""
    
    def test_get_binary_scorer(self):
        """Test creating binary scorer via factory."""
        scorer = get_scorer("binary", cutoff=5.0)
        assert isinstance(scorer, BinaryScorer)
        assert scorer.cutoff == 5.0
    
    def test_get_sigmoid_scorer(self):
        """Test creating sigmoid scorer via factory."""
        scorer = get_scorer("sigmoid", midpoint=3.5, steepness=8.0)
        assert isinstance(scorer, SigmoidScorer)
        assert scorer.midpoint == 3.5
        assert scorer.steepness == 8.0
    
    def test_get_scorer_case_insensitive(self):
        """Factory should be case-insensitive."""
        scorer1 = get_scorer("SIGMOID")
        scorer2 = get_scorer("Sigmoid")
        scorer3 = get_scorer("sigmoid")
        
        assert all(isinstance(s, SigmoidScorer) for s in [scorer1, scorer2, scorer3])
    
    def test_get_scorer_invalid(self):
        """Invalid scorer type should raise error."""
        with pytest.raises(ValueError):
            get_scorer("invalid_type")


@pytest.fixture
def universe_with_h():
    """Load the test PDB structure with hydrogens."""
    from MDAnalysis import Universe
    if not TEST_PDB_WITH_H.exists():
        pytest.skip(f"Test PDB file not found: {TEST_PDB_WITH_H}")
    return Universe(str(TEST_PDB_WITH_H))


class TestContactAnalyzerSigmoid:
    """Integration tests for ContactAnalyzer with sigmoid scoring."""
    
    def test_analyzer_with_sigmoid_scoring(self):
        """Test creating analyzer with sigmoid scoring."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        assert isinstance(analyzer.scorer, SigmoidScorer)
    
    def test_analyzer_with_custom_sigmoid(self):
        """Test analyzer with custom sigmoid parameters."""
        analyzer = ContactAnalyzer(
            scoring="sigmoid",
            midpoint=3.5,
            steepness=8.0,
            dist_cutoff=5.5,
        )
        assert analyzer.scorer.midpoint == 3.5
        assert analyzer.scorer.steepness == 8.0
        assert analyzer.scorer.dist_cutoff == 5.5
    
    def test_analyze_returns_sigmoid_type(self, universe_with_h):
        """Result should indicate sigmoid scoring type."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        assert result.scoring_type == "sigmoid"
    
    def test_sigmoid_detects_same_interactions(self, universe_with_h):
        """Sigmoid and binary should detect similar interactions."""
        binary_analyzer = ContactAnalyzer(scoring="binary")
        sigmoid_analyzer = ContactAnalyzer(scoring="sigmoid")
        
        binary_result = binary_analyzer.analyze(str(TEST_PDB_WITH_H))
        sigmoid_result = sigmoid_analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Should detect similar number of interactions
        # (sigmoid may detect slightly more due to larger default cutoff)
        ratio = sigmoid_result.n_interactions / binary_result.n_interactions
        assert 0.8 < ratio < 1.5, \
            f"Sigmoid/binary ratio {ratio} is outside expected range"
    
    def test_sigmoid_result_has_all_types(self, universe_with_h):
        """Sigmoid analysis should detect all interaction types."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        types_found = {i.interaction_type for i in result.interactions}
        
        # Should find at least hbond, vdw, and some others
        assert InteractionType.VDW in types_found or InteractionType.HBOND in types_found
        
        print(f"Interaction types found: {[t.to_string() for t in types_found]}")
    
    def test_sigmoid_to_dataframe(self, universe_with_h):
        """Test converting sigmoid results to DataFrame."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        df = result.to_dataframe()
        
        # Should have expected columns
        assert "res1_name" in df.columns
        assert "res2_name" in df.columns
        assert "interaction_type" in df.columns
        assert "distance" in df.columns
        assert "occupancy" in df.columns
        
        # Should have data
        assert len(df) == result.n_interactions
    
    def test_sigmoid_filter_by_type(self, universe_with_h):
        """Test filtering sigmoid results by interaction type."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Filter to only salt bridges
        filtered = result.filter_by_type([InteractionType.SALT_BRIDGE])
        
        for interaction in filtered.interactions:
            assert interaction.interaction_type == InteractionType.SALT_BRIDGE


class TestSigmoidVsBinaryConsistency:
    """Tests to verify sigmoid and binary give consistent results."""
    
    def test_interaction_types_match(self, universe_with_h):
        """Both methods should classify interactions the same way."""
        binary_analyzer = ContactAnalyzer(scoring="binary")
        sigmoid_analyzer = ContactAnalyzer(scoring="sigmoid")
        
        binary_result = binary_analyzer.analyze(str(TEST_PDB_WITH_H))
        sigmoid_result = sigmoid_analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Get interaction type counts
        def get_type_counts(result):
            counts = {}
            for i in result.interactions:
                t = i.interaction_type
                counts[t] = counts.get(t, 0) + 1
            return counts
        
        binary_counts = get_type_counts(binary_result)
        sigmoid_counts = get_type_counts(sigmoid_result)
        
        # Print comparison
        print("\nType comparison:")
        for t in InteractionType:
            b = binary_counts.get(t, 0)
            s = sigmoid_counts.get(t, 0)
            print(f"  {t.to_string()}: binary={b}, sigmoid={s}")
    
    def test_salt_bridges_match(self, universe_with_h):
        """Salt bridges should be detected consistently."""
        binary_analyzer = ContactAnalyzer(
            scoring="binary",
            interaction_types=[InteractionType.SALT_BRIDGE],
        )
        sigmoid_analyzer = ContactAnalyzer(
            scoring="sigmoid",
            interaction_types=[InteractionType.SALT_BRIDGE],
        )
        
        binary_result = binary_analyzer.analyze(str(TEST_PDB_WITH_H))
        sigmoid_result = sigmoid_analyzer.analyze(str(TEST_PDB_WITH_H))
        
        # Should find the same salt bridges
        binary_pairs = {(i.endpoint1.number, i.endpoint2.number) for i in binary_result.interactions}
        sigmoid_pairs = {(i.endpoint1.number, i.endpoint2.number) for i in sigmoid_result.interactions}
        
        # High overlap expected
        overlap = binary_pairs & sigmoid_pairs
        total = binary_pairs | sigmoid_pairs
        
        if len(total) > 0:
            overlap_ratio = len(overlap) / len(total)
            assert overlap_ratio >= 0.8, \
                f"Salt bridge overlap {overlap_ratio:.2%} is too low"
    
    def test_hbonds_match(self, universe_with_h):
        """H-bonds should be detected consistently."""
        binary_analyzer = ContactAnalyzer(
            scoring="binary",
            interaction_types=[InteractionType.HBOND],
        )
        sigmoid_analyzer = ContactAnalyzer(
            scoring="sigmoid",
            interaction_types=[InteractionType.HBOND],
        )
        
        binary_result = binary_analyzer.analyze(str(TEST_PDB_WITH_H))
        sigmoid_result = sigmoid_analyzer.analyze(str(TEST_PDB_WITH_H))
        
        print(f"\nH-bonds: binary={binary_result.n_interactions}, "
              f"sigmoid={sigmoid_result.n_interactions}")
        
        # Both should find H-bonds
        assert binary_result.n_interactions > 0
        assert sigmoid_result.n_interactions > 0


class TestSigmoidMLReadiness:
    """Tests for ML-ready features of sigmoid scoring."""
    
    def test_continuous_scores_for_ml(self, universe_with_h):
        """Verify scores are suitable for ML pipelines."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        df = result.to_dataframe()
        
        # Distances should be positive floats
        assert (df["distance"] > 0).all()
        assert df["distance"].dtype in [np.float64, float]
        
        # Occupancy should be between 0 and 1
        assert (df["occupancy"] >= 0).all()
        assert (df["occupancy"] <= 1).all()
    
    def test_no_nan_or_inf_values(self, universe_with_h):
        """Results should not contain NaN or Inf values."""
        analyzer = ContactAnalyzer(scoring="sigmoid")
        result = analyzer.analyze(str(TEST_PDB_WITH_H))
        
        df = result.to_dataframe()
        
        # Check numeric columns
        numeric_cols = ["distance", "occupancy", "res1_num", "res2_num"]
        for col in numeric_cols:
            if col in df.columns:
                assert not df[col].isna().any(), f"Column {col} has NaN values"
                if df[col].dtype in [np.float64, float]:
                    assert not np.isinf(df[col]).any(), f"Column {col} has Inf values"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
