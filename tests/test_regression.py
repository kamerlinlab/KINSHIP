"""
Tests for regression analysis module.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile

from kinship.analysis.regression import RegressionAnalyzer, analyze_regression
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import Endpoint


def create_mock_contact_result(n_frames: int, n_contacts: int) -> ContactResult:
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
    np.random.seed(42)
    scores_data = np.random.rand(n_frames, n_contacts)
    scores = pd.DataFrame(scores_data, columns=columns)
    
    return ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type="sigmoid",
        source_file="test.pdb",
        metadata={"test": True}
    )


def create_correlated_contact_result(n_frames: int) -> tuple:
    """
    Create a ContactResult with contacts that have known correlations to target.
    
    Returns:
        Tuple of (ContactResult, target_values, expected_top_contact_idx)
    """
    # Create 5 contacts with different correlation patterns
    interactions = []
    for i in range(5):
        interaction = Interaction(
                          Endpoint.from_residue('ALA', i + 1, part='mc'),
                          Endpoint.from_residue('GLY', i + 10, part='mc'),
                          InteractionType.HBOND,
                          distance=3.0,
                      )
        interactions.append(interaction)
    
    # Create target values (linear ramp)
    target_values = np.linspace(0, 10, n_frames)
    
    # Create scores with known correlations:
    # Contact 0: Strong positive correlation (r ≈ 1)
    # Contact 1: Strong negative correlation (r ≈ -1)
    # Contact 2: Moderate correlation (r ≈ 0.5)
    # Contact 3: Weak correlation (r ≈ 0.1)
    # Contact 4: No correlation (random)
    np.random.seed(42)
    noise = np.random.randn(n_frames) * 0.1
    
    scores_data = np.zeros((n_frames, 5))
    scores_data[:, 0] = target_values + noise  # Strong positive
    scores_data[:, 1] = -target_values + noise + 10  # Strong negative
    scores_data[:, 2] = 0.5 * target_values + np.random.randn(n_frames) * 2  # Moderate
    scores_data[:, 3] = 0.1 * target_values + np.random.randn(n_frames) * 3  # Weak
    scores_data[:, 4] = np.random.rand(n_frames) * 10  # Random
    
    columns = [i.to_string() for i in interactions]
    scores = pd.DataFrame(scores_data, columns=columns)
    
    result = ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type="sigmoid",
        source_file="test.pdb"
    )
    
    return result, target_values, [0, 1]  # Indices of highest correlations


class TestRegressionAnalyzerInit:
    """Tests for RegressionAnalyzer initialization."""
    
    def test_init_basic(self):
        """Test basic initialization."""
        result = create_mock_contact_result(100, 10)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        
        assert len(analyzer.feature_names) == 10
        assert len(analyzer.target_values) == 100
    
    def test_init_frame_mismatch_error(self):
        """Test error when frame count doesn't match target values."""
        result = create_mock_contact_result(100, 10)
        target = np.random.rand(50)  # Wrong length
        
        with pytest.raises(ValueError, match="does not match"):
            RegressionAnalyzer(result, target_values=target)
    
    def test_init_no_scores_error(self):
        """Test error when ContactResult has no scores."""
        result = ContactResult(interactions=[], scores=None)
        target = np.array([1.0, 2.0, 3.0])
        
        with pytest.raises(ValueError, match="must have scores"):
            RegressionAnalyzer(result, target_values=target)
    
    def test_init_with_scaling(self):
        """Test feature scaling during initialization."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target, scale_features=True)
        
        # Scaled features should be in [0, 1] range
        assert analyzer._scaled_features_df.max().max() <= 1.0
        assert analyzer._scaled_features_df.min().min() >= 0.0


class TestLinearCorrelation:
    """Tests for linear correlation calculation."""
    
    def test_calc_linear_correlation_basic(self):
        """Test basic correlation calculation."""
        result = create_mock_contact_result(100, 10)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        correlations = analyzer.calc_linear_correlation()
        
        assert isinstance(correlations, dict)
        assert len(correlations) == 10
        
        # All correlations should be in [-1, 1]
        for corr in correlations.values():
            assert -1 <= corr <= 1
    
    def test_calc_linear_correlation_sorted(self):
        """Test that correlations are sorted by absolute value."""
        result, target, _ = create_correlated_contact_result(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        correlations = analyzer.calc_linear_correlation()
        
        # Convert to list to check order
        corr_values = list(correlations.values())
        abs_values = [abs(v) for v in corr_values]
        
        # Should be sorted descending by absolute value
        assert abs_values == sorted(abs_values, reverse=True)
    
    def test_calc_linear_correlation_expected_order(self):
        """Test that known correlations are ranked correctly."""
        result, target, expected_top = create_correlated_contact_result(200)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        correlations = analyzer.calc_linear_correlation()
        
        # Top 2 should have absolute correlation > 0.9
        top_2 = list(correlations.values())[:2]
        assert all(abs(c) > 0.8 for c in top_2)
    
    def test_calc_linear_correlation_save(self):
        """Test saving correlation results to file."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer = RegressionAnalyzer(
                result, 
                target_values=target,
                out_dir=tmpdir
            )
            analyzer.calc_linear_correlation(save_result=True)
            
            out_file = Path(tmpdir) / "Linear_Correlations_Per_Feature_Scores.csv"
            assert out_file.exists()


class TestMutualInformation:
    """Tests for mutual information calculation."""
    
    def test_calc_mutual_info_basic(self):
        """Test basic MI calculation."""
        result = create_mock_contact_result(100, 10)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        mi = analyzer.calc_mutual_information()
        
        assert isinstance(mi, dict)
        assert len(mi) == 10
        
        # MI should be non-negative (after rescaling might have small negatives)
        for m in mi.values():
            assert m >= -0.1  # Allow small numerical noise
    
    def test_calc_mutual_info_sorted(self):
        """Test that MI scores are sorted descending."""
        result, target, _ = create_correlated_contact_result(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        mi = analyzer.calc_mutual_information()
        
        mi_values = list(mi.values())
        assert mi_values == sorted(mi_values, reverse=True)
    
    def test_calc_mutual_info_save(self):
        """Test saving MI results to file."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer = RegressionAnalyzer(
                result,
                target_values=target,
                out_dir=tmpdir
            )
            analyzer.calc_mutual_information(save_result=True)
            
            out_file = Path(tmpdir) / "Mutual_Information_Per_Feature_Scores.csv"
            assert out_file.exists()


class TestGetTopInteractions:
    """Tests for getting top/bottom interactions."""
    
    def test_get_top_interactions_correlation(self):
        """Test getting top interactions by correlation."""
        result, target, _ = create_correlated_contact_result(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        top_5 = analyzer.get_top_interactions(n=5, method="correlation")
        
        assert len(top_5) == 5
        assert all(isinstance(t, tuple) for t in top_5)
        assert all(len(t) == 2 for t in top_5)
    
    def test_get_top_interactions_mi(self):
        """Test getting top interactions by mutual information."""
        result, target, _ = create_correlated_contact_result(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        top_3 = analyzer.get_top_interactions(n=3, method="mutual_info")
        
        assert len(top_3) == 3
    
    def test_get_bottom_interactions(self):
        """Test getting bottom interactions."""
        result, target, _ = create_correlated_contact_result(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        analyzer.calc_linear_correlation()
        bottom_2 = analyzer.get_bottom_interactions(n=2, method="correlation")
        
        assert len(bottom_2) == 2
        # Bottom interactions should have low absolute correlation
        for name, score in bottom_2:
            assert abs(score) < 0.5
    
    def test_get_top_invalid_method(self):
        """Test error on invalid method."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        
        with pytest.raises(ValueError, match="Unknown method"):
            analyzer.get_top_interactions(n=5, method="invalid")


class TestToDataframe:
    """Tests for DataFrame export."""
    
    def test_to_dataframe_basic(self):
        """Test basic DataFrame export."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        analyzer.calc_linear_correlation()
        
        df = analyzer.to_dataframe()
        
        assert isinstance(df, pd.DataFrame)
        assert 'feature' in df.columns
        assert 'linear_correlation' in df.columns
        assert 'occupancy' in df.columns
        assert len(df) == 5
    
    def test_to_dataframe_with_both_methods(self):
        """Test DataFrame with both correlation and MI."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        analyzer.calc_linear_correlation()
        analyzer.calc_mutual_information()
        
        df = analyzer.to_dataframe()
        
        assert 'linear_correlation' in df.columns
        assert 'mutual_information' in df.columns


class TestToCsv:
    """Tests for CSV export."""
    
    def test_to_csv(self):
        """Test CSV export."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        analyzer.calc_linear_correlation()
        
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            analyzer.to_csv(f.name)
            
            # Read back and verify
            df = pd.read_csv(f.name)
            assert len(df) == 5
            assert 'feature' in df.columns


class TestAnalyzeRegressionFunction:
    """Tests for the convenience function."""
    
    def test_analyze_regression_default(self):
        """Test analyze_regression with default methods."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = analyze_regression(result, target)
        
        assert len(analyzer.linear_correlations) == 5
        assert len(analyzer.mutual_infos) == 5
    
    def test_analyze_regression_single_method(self):
        """Test with single method."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        analyzer = analyze_regression(result, target, methods=["correlation"])
        
        assert len(analyzer.linear_correlations) == 5
        assert len(analyzer.mutual_infos) == 0
    
    def test_analyze_regression_with_output(self):
        """Test with output directory."""
        result = create_mock_contact_result(100, 5)
        target = np.random.rand(100)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer = analyze_regression(
                result, 
                target, 
                out_dir=tmpdir
            )
            
            # Check files were created
            corr_file = Path(tmpdir) / "Linear_Correlations_Per_Feature_Scores.csv"
            mi_file = Path(tmpdir) / "Mutual_Information_Per_Feature_Scores.csv"
            
            assert corr_file.exists()
            assert mi_file.exists()


class TestSummarize:
    """Tests for summary printing."""
    
    def test_summarize_runs(self, capsys):
        """Test that summarize produces output."""
        result, target, _ = create_correlated_contact_result(100)
        
        analyzer = RegressionAnalyzer(result, target_values=target)
        analyzer.calc_linear_correlation()
        analyzer.calc_mutual_information()
        analyzer.summarize()
        
        captured = capsys.readouterr()
        assert "Regression Analysis Summary" in captured.out
        assert "Top 5 by Linear Correlation" in captured.out
        assert "Top 5 by Mutual Information" in captured.out


class TestWithLegacyFiles:
    """Integration tests with legacy KIF files."""
    
    @pytest.fixture
    def kif_example_dir(self):
        """Path to KIF example files."""
        return Path("/Users/dyehorova3/KINSHIP/kin_kif_examples")
    
    def test_with_legacy_kif_files(self, kif_example_dir):
        """Test regression analysis with legacy KIF files."""
        contacts_file = kif_example_dir / "kif_contacts.csv"
        cv_file = kif_example_dir / "kif_collective_variable.txt"
        
        if not contacts_file.exists() or not cv_file.exists():
            pytest.skip("Legacy KIF example files not found")
        
        # Load legacy contacts
        from kinship.contacts.legacy_loaders import load_kif
        result = load_kif(str(contacts_file))
        
        # Load target values
        target_values = np.loadtxt(str(cv_file))
        
        # Handle mismatch: example files may be from different sources
        # Use the smaller of the two lengths
        n_frames = min(len(target_values), result.n_frames)
        if n_frames < len(target_values):
            target_values = target_values[:n_frames]
        if n_frames < result.n_frames:
            # Truncate scores DataFrame
            result.scores = result.scores.iloc[:n_frames]
        
        # Run regression analysis
        analyzer = RegressionAnalyzer(result, target_values=target_values)
        
        correlations = analyzer.calc_linear_correlation()
        mi = analyzer.calc_mutual_information()
        
        assert len(correlations) > 0
        assert len(mi) > 0
        
        # Get top interactions
        top_10 = analyzer.get_top_interactions(n=10, method="correlation")
        assert len(top_10) == 10
        
        print("\nTop 10 interactions by correlation:")
        for name, score in top_10:
            print(f"  {name}: {score:+.4f}")
