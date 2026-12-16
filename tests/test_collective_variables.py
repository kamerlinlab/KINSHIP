"""
Tests for collective variable extraction utilities.
"""

import pytest
import numpy as np
from numpy.testing import assert_array_almost_equal

from MDAnalysis import Universe
pytest.importorskip("MDAnalysisTests", reason="MDAnalysis test data is optional")
from MDAnalysis.tests.datafiles import PSF, DCD

from kinship.analysis.collective_variables import (
    extract_rmsd,
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
    normalize_cv,
)


@pytest.fixture(scope="module")
def universe():
    """Create a test Universe from MDAnalysis test files."""
    return Universe(PSF, DCD)


@pytest.fixture(scope="module") 
def n_frames(universe):
    """Get the number of frames in the test trajectory."""
    return len(universe.trajectory)


class TestExtractRmsd:
    """Tests for RMSD extraction."""
    
    def test_extract_rmsd_basic(self, universe, n_frames):
        """Test basic RMSD extraction."""
        rmsd = extract_rmsd(universe, selection="protein and name CA")
        
        assert isinstance(rmsd, np.ndarray)
        assert len(rmsd) == n_frames
        assert rmsd.dtype == np.float64
    
    def test_extract_rmsd_first_frame_zero(self, universe):
        """First frame should have ~0 RMSD when using first frame as reference."""
        rmsd = extract_rmsd(universe, selection="protein and name CA")
        
        # First frame compared to itself should be ~0
        assert rmsd[0] < 0.01
    
    def test_extract_rmsd_positive_values(self, universe):
        """RMSD values should be non-negative."""
        rmsd = extract_rmsd(universe, selection="protein and name CA")
        
        assert np.all(rmsd >= 0)
    
    def test_extract_rmsd_with_reference(self, universe):
        """Test RMSD with explicit reference."""
        # Use the universe itself as reference (first frame)
        rmsd = extract_rmsd(
            universe, 
            reference=universe,
            selection="protein and name CA"
        )
        
        assert len(rmsd) == len(universe.trajectory)
    
    def test_extract_rmsd_no_superposition(self, universe):
        """Test RMSD without superposition."""
        rmsd_with = extract_rmsd(
            universe, 
            selection="protein and name CA",
            superposition=True
        )
        rmsd_without = extract_rmsd(
            universe,
            selection="protein and name CA", 
            superposition=False
        )
        
        # Without superposition should generally give larger RMSD
        # (unless structure doesn't translate/rotate)
        assert len(rmsd_with) == len(rmsd_without)


class TestExtractDistance:
    """Tests for distance extraction."""
    
    def test_extract_distance_basic(self, universe, n_frames):
        """Test basic distance extraction."""
        dist = extract_distance(
            universe,
            selection1="resid 1 and name CA",
            selection2="resid 50 and name CA"
        )
        
        assert isinstance(dist, np.ndarray)
        assert len(dist) == n_frames
    
    def test_extract_distance_positive(self, universe):
        """Distances should be positive."""
        dist = extract_distance(
            universe,
            selection1="resid 1 and name CA",
            selection2="resid 50 and name CA"
        )
        
        assert np.all(dist > 0)
    
    def test_extract_distance_com_vs_atom(self, universe):
        """Test COM vs single atom mode."""
        # For single atom selections, both should give same result
        dist_com = extract_distance(
            universe,
            selection1="resid 1 and name CA",
            selection2="resid 50 and name CA",
            use_center_of_mass=True
        )
        dist_atom = extract_distance(
            universe,
            selection1="resid 1 and name CA", 
            selection2="resid 50 and name CA",
            use_center_of_mass=False
        )
        
        # Should be very close for single-atom selections (small floating point differences)
        assert_array_almost_equal(dist_com, dist_atom, decimal=4)
    
    def test_extract_distance_invalid_selection(self, universe):
        """Test error on invalid selection."""
        with pytest.raises(ValueError, match="matched no atoms"):
            extract_distance(
                universe,
                selection1="resid 99999",
                selection2="resid 1"
            )


class TestExtractAngle:
    """Tests for angle extraction."""
    
    def test_extract_angle_basic(self, universe, n_frames):
        """Test basic angle extraction."""
        angle = extract_angle(
            universe,
            selection1="resid 1 and name CA",
            selection2="resid 25 and name CA",
            selection3="resid 50 and name CA"
        )
        
        assert isinstance(angle, np.ndarray)
        assert len(angle) == n_frames
    
    def test_extract_angle_range(self, universe):
        """Angles should be in valid range [0, 180]."""
        angle = extract_angle(
            universe,
            selection1="resid 1 and name CA",
            selection2="resid 25 and name CA",
            selection3="resid 50 and name CA"
        )
        
        assert np.all(angle >= 0)
        assert np.all(angle <= 180)
    
    def test_extract_angle_invalid_selection(self, universe):
        """Test error on invalid selection."""
        with pytest.raises(ValueError, match="matched no atoms"):
            extract_angle(
                universe,
                selection1="resid 1 and name CA",
                selection2="resid 99999 and name CA",
                selection3="resid 50 and name CA"
            )


class TestExtractDihedral:
    """Tests for dihedral angle extraction."""
    
    def test_extract_dihedral_basic(self, universe, n_frames):
        """Test basic dihedral extraction."""
        dihedral = extract_dihedral(
            universe,
            selection1="resid 1 and name N",
            selection2="resid 1 and name CA",
            selection3="resid 1 and name C",
            selection4="resid 2 and name N"
        )
        
        assert isinstance(dihedral, np.ndarray)
        assert len(dihedral) == n_frames
    
    def test_extract_dihedral_range(self, universe):
        """Dihedrals should be in range [-180, 180]."""
        dihedral = extract_dihedral(
            universe,
            selection1="resid 1 and name N",
            selection2="resid 1 and name CA",
            selection3="resid 1 and name C",
            selection4="resid 2 and name N"
        )
        
        assert np.all(dihedral >= -180)
        assert np.all(dihedral <= 180)


class TestExtractRadiusOfGyration:
    """Tests for radius of gyration extraction."""
    
    def test_extract_rog_basic(self, universe, n_frames):
        """Test basic RoG extraction."""
        rog = extract_radius_of_gyration(universe, selection="protein")
        
        assert isinstance(rog, np.ndarray)
        assert len(rog) == n_frames
    
    def test_extract_rog_positive(self, universe):
        """RoG should be positive."""
        rog = extract_radius_of_gyration(universe, selection="protein")
        
        assert np.all(rog > 0)
    
    def test_extract_rog_invalid_selection(self, universe):
        """Test error on invalid selection."""
        with pytest.raises(ValueError, match="matched no atoms"):
            extract_radius_of_gyration(universe, selection="resid 99999")


class TestExtractCustom:
    """Tests for custom CV extraction."""
    
    def test_extract_custom_basic(self, universe, n_frames):
        """Test custom extractor function."""
        def z_center(u):
            return u.select_atoms("protein").center_of_mass()[2]
        
        z_values = extract_custom(universe, z_center)
        
        assert isinstance(z_values, np.ndarray)
        assert len(z_values) == n_frames
    
    def test_extract_custom_lambda(self, universe, n_frames):
        """Test with lambda function."""
        n_atoms_func = lambda u: float(len(u.select_atoms("protein")))
        
        result = extract_custom(universe, n_atoms_func)
        
        assert len(result) == n_frames
        # Number of atoms should be constant
        assert np.all(result == result[0])


class TestNormalizeCv:
    """Tests for CV normalization."""
    
    def test_normalize_minmax(self):
        """Test min-max normalization."""
        values = np.array([0, 5, 10, 15, 20])
        normalized = normalize_cv(values, method="minmax")
        
        assert normalized.min() == 0.0
        assert normalized.max() == 1.0
        assert_array_almost_equal(normalized, [0.0, 0.25, 0.5, 0.75, 1.0])
    
    def test_normalize_zscore(self):
        """Test z-score normalization."""
        values = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
        normalized = normalize_cv(values, method="zscore")
        
        assert abs(normalized.mean()) < 1e-10
        assert abs(normalized.std() - 1.0) < 1e-10
    
    def test_normalize_constant_values(self):
        """Test normalization of constant values."""
        values = np.array([5.0, 5.0, 5.0, 5.0])
        
        # Should return zeros (can't normalize constant)
        normalized_mm = normalize_cv(values, method="minmax")
        assert np.all(normalized_mm == 0)
        
        normalized_z = normalize_cv(values, method="zscore")
        assert np.all(normalized_z == 0)
    
    def test_normalize_invalid_method(self):
        """Test error on invalid method."""
        values = np.array([1, 2, 3])
        
        with pytest.raises(ValueError, match="Unknown normalization method"):
            normalize_cv(values, method="invalid")
