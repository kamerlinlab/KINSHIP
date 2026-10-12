#!/usr/bin/env python
"""
Test script for KINSHIP ligand interaction module.

Note: Full AP-Net integration tests require external data files.
These tests verify basic class functionality.
"""

import pytest
import numpy as np
from kinship.ligand import InteractionClassifier, SAPTComponents
from kinship.contacts import InteractionType


class TestInteractionClassifier:
    """Tests for the interaction classifier."""
    
    def test_classifier_initialization(self):
        """Test creating an InteractionClassifier."""
        classifier = InteractionClassifier()
        assert classifier is not None
    
    def test_classify_simple(self):
        """Test simple classification of SAPT components."""
        classifier = InteractionClassifier()
        
        # Test salt bridge (strong electrostatic)
        sapt = SAPTComponents(elst=-5.0, exch=2.0, ind=-1.0, disp=-0.5)
        result = classifier.classify_simple(sapt, 'N', 'O', 3.0)
        
        # Should be some type of interaction
        assert result in [InteractionType.SALT_BRIDGE, InteractionType.HBOND]
    
    def test_classify_hydrophobic(self):
        """Test classification of hydrophobic interactions."""
        classifier = InteractionClassifier()
        
        # Weak interactions dominated by dispersion
        sapt = SAPTComponents(elst=-0.3, exch=0.5, ind=-0.2, disp=-1.5)
        result = classifier.classify_simple(sapt, 'C', 'C', 4.0)
        
        # Should be hydrophobic or other
        assert result in [InteractionType.HYDROPHOBIC, InteractionType.VDW]
    
    def test_classify_vdw(self):
        """Test classification of van der Waals interactions."""
        classifier = InteractionClassifier()
        
        # Very weak interactions
        sapt = SAPTComponents(elst=-0.2, exch=0.1, ind=-0.1, disp=-0.3)
        result = classifier.classify_simple(sapt, 'C', 'N', 4.5)
        
        # Should be VDW or other
        assert result in [InteractionType.VDW, InteractionType.HYDROPHOBIC]


class TestSAPTComponents:
    """Tests for SAPT energy components."""
    
    def test_sapt_initialization(self):
        """Test creating SAPT components."""
        sapt = SAPTComponents(elst=-5.0, exch=2.0, ind=-1.0, disp=-0.5)
        
        assert sapt.elst == -5.0
        assert sapt.exch == 2.0
        assert sapt.ind == -1.0
        assert sapt.disp == -0.5
    
    def test_sapt_total_energy(self):
        """Test total energy calculation."""
        sapt = SAPTComponents(elst=-5.0, exch=2.0, ind=-1.0, disp=-0.5)
        
        expected_total = -5.0 + 2.0 - 1.0 - 0.5  # = -4.5
        assert abs(sapt.total - expected_total) < 0.001


class TestLigandModuleImports:
    """Test that ligand module imports correctly."""
    
    def test_apnet_predictor_import(self):
        """Test that APNetPredictor can be imported."""
        from kinship.ligand import APNetPredictor
        assert APNetPredictor is not None
    
    def test_ligand_analyzer_import(self):
        """Test that LigandInteractionAnalyzer can be imported."""
        from kinship.ligand import LigandInteractionAnalyzer
        assert LigandInteractionAnalyzer is not None

    def test_default_apnet_models_live_beside_the_package(self):
        from kinship.ligand.apnet_predictor import default_apnet_model_dir

        models = default_apnet_model_dir()
        assert models.name == "models"
        assert models.parent.name == "AP-Net"
        assert (models / "Elst_paper1").is_dir()
    
    def test_interaction_classifier_import(self):
        """Test that InteractionClassifier can be imported."""
        from kinship.ligand import InteractionClassifier
        assert InteractionClassifier is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
