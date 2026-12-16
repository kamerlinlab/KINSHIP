"""
Tests for KINSHIP contact result serialization.

These tests verify that ContactResult objects can be correctly
saved to and loaded from various file formats.
"""

import pytest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from kinship.contacts import ContactAnalyzer
from kinship.core.serialization import save, load
from kinship.core import ContactResult, InteractionType
from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint


# Test data path
TEST_DATA_DIR = Path(__file__).parent
TEST_PDB_WITH_H = TEST_DATA_DIR / "1XTS_with_H.pdb"


@pytest.fixture
def sample_result():
    """Create a sample ContactResult for testing."""
    interactions = [
                Interaction(
            Endpoint.from_residue('ARG', 45, part='sc'),
            Endpoint.from_residue('GLU', 78, part='sc'),
            InteractionType.SALT_BRIDGE,
            distance=3.2,
            occupancy=0.85,
        ),
                Interaction(
            Endpoint.from_residue('SER', 12, part='sc'),
            Endpoint.from_residue('ASN', 34, part='sc'),
            InteractionType.HBOND,
            distance=2.9,
            occupancy=0.92,
        ),
                Interaction(
            Endpoint.from_residue('LEU', 5, part='sc'),
            Endpoint.from_residue('VAL', 89, part='sc'),
            InteractionType.HYDROPHOBIC,
            distance=4.1,
            occupancy=0.75,
        ),
    ]
    
    # Create a simple scores DataFrame
    scores = pd.DataFrame({
        "ARG45-GLU78_saltbridge_sc-sc": [1.0, 1.0, 0.0, 1.0, 1.0],
        "SER12-ASN34_hbond_sc-sc": [1.0, 1.0, 1.0, 1.0, 0.0],
        "LEU5-VAL89_hydrophobic_sc-sc": [1.0, 0.0, 1.0, 1.0, 0.0],
    })
    
    return ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type="binary",
        source_file="/path/to/test.pdb",
        metadata={"analyzed_frames": 5, "analyzer_version": "1.0.0"},
    )


@pytest.fixture
def real_result():
    """Create a result from actual PDB analysis."""
    if not TEST_PDB_WITH_H.exists():
        pytest.skip(f"Test PDB file not found: {TEST_PDB_WITH_H}")
    
    analyzer = ContactAnalyzer(scoring="sigmoid")
    return analyzer.analyze(str(TEST_PDB_WITH_H))


class TestJSONSerialization:
    """Tests for JSON format serialization."""
    
    def test_save_load_json(self, sample_result):
        """Test saving and loading JSON format."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            # Save
            sample_result.save(filepath)
            assert filepath.exists()
            
            # Load
            loaded = ContactResult.load(filepath)
            
            # Verify
            assert loaded.n_interactions == sample_result.n_interactions
            assert loaded.scoring_type == sample_result.scoring_type
            assert loaded.source_file == sample_result.source_file
            
        finally:
            filepath.unlink()

    def test_water_endpoint_metadata_preserved(self, tmp_path):
        interaction = Interaction(
                          Endpoint.from_residue('SER', 10, part='sc', water_info={'coordinate': [1.0, 0.0, 0.0]}),
                          Endpoint.from_residue('WCL', 1001, part='sc', water_info={'site_id': 1001, 'center': [0.0, 0.0, 0.0], 'contributing_waters': [501, 502]}),
                          InteractionType.HBOND,
                          metadata={'active_region': True},
                      )
        result = ContactResult(interactions=[interaction])
        filepath = tmp_path / "water.json"

        result.save(filepath)
        loaded = ContactResult.load(filepath).interactions[0]

        assert loaded.metadata == {"active_region": True}
        assert loaded.endpoint1.kind.value == "protein"
        assert loaded.endpoint1.coordinate == (1.0, 0.0, 0.0)
        assert loaded.endpoint1.water_info == {}
        assert loaded.endpoint2.water_info["site_id"] == 1001
        assert loaded.endpoint2.water_info["contributing_waters"] == [501, 502]
    
    def test_json_interactions_preserved(self, sample_result):
        """Test that interactions are preserved in JSON."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            # Check interaction details
            for orig, loaded_int in zip(sample_result.interactions, loaded.interactions):
                assert loaded_int.endpoint1.name == orig.endpoint1.name
                assert loaded_int.endpoint1.number == orig.endpoint1.number
                assert loaded_int.endpoint2.name == orig.endpoint2.name
                assert loaded_int.endpoint2.number == orig.endpoint2.number
                assert loaded_int.interaction_type == orig.interaction_type
                assert abs(loaded_int.distance - orig.distance) < 0.001
                assert abs(loaded_int.occupancy - orig.occupancy) < 0.001
                
        finally:
            filepath.unlink()
    
    def test_json_scores_preserved(self, sample_result):
        """Test that scores DataFrame is preserved in JSON."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            # Check scores
            assert loaded.scores is not None
            assert loaded.scores.shape == sample_result.scores.shape
            assert list(loaded.scores.columns) == list(sample_result.scores.columns)
            np.testing.assert_array_almost_equal(
                loaded.scores.values,
                sample_result.scores.values,
            )
                
        finally:
            filepath.unlink()
    
    def test_json_metadata_preserved(self, sample_result):
        """Test that metadata is preserved in JSON."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.metadata == sample_result.metadata
                
        finally:
            filepath.unlink()
    
    def test_json_is_readable(self, sample_result):
        """Test that JSON output is human-readable."""
        import json
        
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            
            # Should be valid JSON
            with open(filepath) as f:
                data = json.load(f)
            
            assert "version" in data
            assert "interactions" in data
            assert "scoring_type" in data
                
        finally:
            filepath.unlink()


class TestPickleSerialization:
    """Tests for pickle format serialization."""
    
    def test_save_load_pickle(self, sample_result):
        """Test saving and loading pickle format."""
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            assert filepath.exists()
            
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == sample_result.n_interactions
            assert loaded.scoring_type == sample_result.scoring_type
            
        finally:
            filepath.unlink()
    
    def test_pickle_extension_variant(self, sample_result):
        """Test .pickle extension works too."""
        with tempfile.NamedTemporaryFile(suffix=".pickle", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == sample_result.n_interactions
            
        finally:
            filepath.unlink()
    
    def test_pickle_preserves_exact_types(self, sample_result):
        """Pickle should preserve exact Python types."""
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            # Same type for interactions
            assert type(loaded.interactions[0]) == type(sample_result.interactions[0])
            
            # Same type for DataFrame
            assert type(loaded.scores) == type(sample_result.scores)
            
        finally:
            filepath.unlink()


class TestHDF5Serialization:
    """Tests for HDF5 format serialization."""
    
    @pytest.fixture(autouse=True)
    def check_h5py(self):
        """Skip if h5py is not available."""
        pytest.importorskip("h5py")
    
    def test_save_load_hdf5(self, sample_result):
        """Test saving and loading HDF5 format."""
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            assert filepath.exists()
            
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == sample_result.n_interactions
            assert loaded.scoring_type == sample_result.scoring_type
            
        finally:
            filepath.unlink()
    
    def test_hdf5_extension_variant(self, sample_result):
        """Test .hdf5 extension works too."""
        with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == sample_result.n_interactions
            
        finally:
            filepath.unlink()
    
    def test_hdf5_interactions_preserved(self, sample_result):
        """Test that interactions are preserved in HDF5."""
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            for orig, loaded_int in zip(sample_result.interactions, loaded.interactions):
                assert loaded_int.endpoint1.name == orig.endpoint1.name
                assert loaded_int.endpoint1.number == orig.endpoint1.number
                assert loaded_int.interaction_type == orig.interaction_type
                
        finally:
            filepath.unlink()
    
    def test_hdf5_numpy_int64_residue_numbers(self):
        """Fast-path residue IDs are NumPy int64 and must round-trip through HDF5."""
        result = ContactResult(
            interactions=[
                Interaction(
                    Endpoint.from_residue("ARG", np.int64(90), part="sc"),
                    Endpoint.from_residue(
                        "HOH",
                        np.int64(501),
                        part="sc",
                        water_info={
                            "water_id": np.int64(501),
                            "contributing_waters": [np.int64(501), np.int64(502)],
                        },
                    ),
                    InteractionType.HBOND,
                    distance=float(np.float64(2.8)),
                )
            ],
            scores=None,
            scoring_type="sigmoid",
            source_file="traj.nc",
            metadata={"n_frames": np.int64(10)},
        )
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            filepath = Path(f.name)
        try:
            result.save(filepath)
            loaded = ContactResult.load(filepath)
            assert loaded.interactions[0].endpoint1.number == 90
            assert loaded.interactions[0].endpoint2.number == 501
        finally:
            filepath.unlink()

    def test_hdf5_scores_preserved(self, sample_result):
        """Test that scores DataFrame is preserved in HDF5."""
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.scores is not None
            np.testing.assert_array_almost_equal(
                loaded.scores.values,
                sample_result.scores.values,
            )
                
        finally:
            filepath.unlink()
    
    def test_hdf5_compressed(self, sample_result):
        """Test that HDF5 uses compression."""
        import h5py
        
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            
            with h5py.File(filepath, "r") as f:
                if "scores" in f:
                    assert f["scores"]["data"].compression == "gzip"
                
        finally:
            filepath.unlink()


class TestModuleLevelFunctions:
    """Tests for module-level save/load functions."""
    
    def test_save_load_module_functions(self, sample_result):
        """Test using module-level save/load."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            save(sample_result, filepath)
            loaded = load(filepath)
            
            assert loaded.n_interactions == sample_result.n_interactions
            
        finally:
            filepath.unlink()
    
    def test_explicit_format(self, sample_result):
        """Test specifying format explicitly."""
        with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            # Explicit format ignores extension
            save(sample_result, filepath, format="json")
            loaded = load(filepath, format="json")
            
            assert loaded.n_interactions == sample_result.n_interactions
            
        finally:
            filepath.unlink()
    
    def test_unknown_extension_raises(self, sample_result):
        """Test that unknown extension raises error."""
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            with pytest.raises(ValueError, match="Unknown file extension"):
                save(sample_result, filepath)
                
        finally:
            filepath.unlink()


class TestRealDataSerialization:
    """Tests with actual PDB analysis results."""
    
    def test_round_trip_json(self, real_result):
        """Test JSON round-trip with real data."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            real_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == real_result.n_interactions
            assert loaded.scoring_type == real_result.scoring_type
            
            # Check a few interactions
            for i in range(min(5, len(loaded.interactions))):
                assert loaded.interactions[i].interaction_type == \
                       real_result.interactions[i].interaction_type
                
        finally:
            filepath.unlink()
    
    def test_round_trip_pickle(self, real_result):
        """Test pickle round-trip with real data."""
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            real_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == real_result.n_interactions
                
        finally:
            filepath.unlink()
    
    def test_round_trip_hdf5(self, real_result):
        """Test HDF5 round-trip with real data."""
        pytest.importorskip("h5py")
        
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            real_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == real_result.n_interactions
                
        finally:
            filepath.unlink()
    
    def test_filtered_result_saves(self, real_result):
        """Test that filtered results can be saved."""
        filtered = real_result.filter_by_type([InteractionType.SALT_BRIDGE])
        
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            filtered.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == filtered.n_interactions
            
            for i in loaded.interactions:
                assert i.interaction_type == InteractionType.SALT_BRIDGE
                
        finally:
            filepath.unlink()


class TestEmptyResult:
    """Tests for edge cases with empty results."""
    
    def test_save_load_empty_result(self):
        """Test saving/loading empty ContactResult."""
        empty = ContactResult(
            interactions=[],
            scores=None,
            scoring_type="binary",
            source_file="",
            metadata={},
        )
        
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            empty.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.n_interactions == 0
            assert loaded.scores is None
                
        finally:
            filepath.unlink()
    
    def test_save_load_no_scores(self, sample_result):
        """Test saving result with no scores DataFrame."""
        sample_result.scores = None
        
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = Path(f.name)
        
        try:
            sample_result.save(filepath)
            loaded = ContactResult.load(filepath)
            
            assert loaded.scores is None
            assert loaded.n_interactions == sample_result.n_interactions
                
        finally:
            filepath.unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
