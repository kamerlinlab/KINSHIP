"""
AP-Net predictor for SAPT0 energy decomposition.

This module wraps the AP-Net neural network for predicting atomic pairwise
interaction energies with SAPT0 decomposition (Elst, Exch, Ind, Disp).
"""

import os
import warnings
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


@dataclass
class AtomPairEnergy:
    """Energy decomposition for a single atom pair."""
    atom_idx_a: int
    atom_idx_b: int
    element_a: str
    element_b: str
    distance: float
    elst: float  # Electrostatic
    exch: float  # Exchange
    ind: float   # Induction
    disp: float  # Dispersion
    
    @property
    def total(self) -> float:
        """Total interaction energy."""
        return self.elst + self.exch + self.ind + self.disp


class APNetIgnoredAtomsWarning(UserWarning):
    """Atoms AP-Net cannot model were left out of the SAPT0 energies."""


# Shown every time, not once per call site: each structure needs its own warning.
warnings.filterwarnings("always", category=APNetIgnoredAtomsWarning)


@dataclass 
class MoleculeData:
    """Data for a molecule (ligand or protein fragment)."""
    coordinates: np.ndarray  # Shape: (N_atoms, 3)
    atomic_numbers: np.ndarray  # Shape: (N_atoms,)
    atom_names: Optional[List[str]] = None
    residue_ids: Optional[List[str]] = None  # For protein: "ResName-ResNum-Chain"
    ignored_atoms: List[str] = field(default_factory=list)  # Left out: element AP-Net cannot model
    excluded_residues: List[str] = field(default_factory=list)  # Nearby non-protein residues left out


def default_apnet_model_dir() -> Path:
    """Weights shipped next to the kinship package: ``<install>/AP-Net/models``."""
    return Path(__file__).resolve().parents[2] / "AP-Net" / "models"


class APNetPredictor:
    """
    Wrapper for AP-Net to predict per-atom-pair SAPT0 interaction energies.
    
    AP-Net predicts interaction energies decomposed into four SAPT0 components:
    - Electrostatic (Elst): Coulomb interactions
    - Exchange (Exch): Pauli repulsion
    - Induction (Ind): Polarization/charge transfer
    - Dispersion (Disp): London dispersion forces
    
    The key feature is that AP-Net predicts energy for EACH atom pair individually,
    allowing us to map interactions to specific residue-ligand contacts.
    
    Attributes:
        model_dir: Path to AP-Net model directory
        models: Dict of loaded model ensembles for each SAPT component
        cutoff: Distance cutoff for interactions (default 8.0 Å)
    """
    
    # Supported elements in AP-Net
    SUPPORTED_ELEMENTS = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 16: 'S'}
    Z_TO_INDEX = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4, 16: 5}
    COMPONENTS = ['Elst', 'Exch', 'Ind', 'Disp']
    
    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        n_ensemble: int = 8,
        cutoff: float = 8.0,
        acsf_nmu: int = 43,
        apsf_nmu: int = 21,
        acsf_eta: int = 100,
        apsf_eta: int = 25,
    ):
        """
        Initialize AP-Net predictor.
        
        Args:
            model_dir: Path to AP-Net models (``Elst_paper1/`` and the rest).
                Defaults to ``AP-Net/models`` next to the kinship package.
            n_ensemble: Number of ensemble members per component (default 8)
            cutoff: Distance cutoff in Angstroms (default 8.0)
            acsf_nmu: ACSF hyperparameter (number of radial gaussians)
            apsf_nmu: APSF hyperparameter (number of angular gaussians)
            acsf_eta: ACSF hyperparameter (gaussian width)
            apsf_eta: APSF hyperparameter (gaussian width)
        """
        self.model_dir = Path(model_dir) if model_dir is not None else default_apnet_model_dir()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"AP-Net models not found at {self.model_dir}. "
                "They belong in AP-Net/models next to the kinship package."
            )
        self.n_ensemble = n_ensemble
        self.cutoff = cutoff
        self.acsf_nmu = acsf_nmu
        self.apsf_nmu = apsf_nmu
        self.acsf_eta = acsf_eta
        self.apsf_eta = apsf_eta
        
        self._models: Optional[Dict[str, List]] = None
        self._tf = None
        self._features_module = None
        
    def _lazy_load_tensorflow(self):
        """Lazily import TensorFlow and load models."""
        if self._tf is not None:
            return
            
        import tensorflow as tf
        tf.keras.backend.set_floatx('float64')
        self._tf = tf
        
    def _lazy_load_models(self):
        """Lazily load model ensembles."""
        if self._models is not None:
            return
            
        self._lazy_load_tensorflow()
        
        # Import AP-Net utilities
        import sys
        apnet_path = str(self.model_dir.parent)
        if apnet_path not in sys.path:
            sys.path.insert(0, apnet_path)
        
        from util import make_model
        
        self._models = {}
        for component in self.COMPONENTS:
            self._models[component] = []
            for i in range(1, self.n_ensemble + 1):
                model = make_model(component, nZ=6, ACSF_nmu=self.acsf_nmu, APSF_nmu=self.apsf_nmu)
                weights_path = self.model_dir / f'{component}_paper{i}' / 'model.h5'
                model.load_weights(str(weights_path))
                self._models[component].append(model)
                
    def _load_features_module(self):
        """Load AP-Net features module."""
        if self._features_module is not None:
            return
            
        import sys
        apnet_path = str(self.model_dir.parent)
        if apnet_path not in sys.path:
            sys.path.insert(0, apnet_path)
            
        import features
        self._features_module = features
        
    def _validate_elements(self, atomic_numbers: np.ndarray, name: str = "molecule") -> None:
        """Check that all elements are supported by AP-Net."""
        unsupported = set(atomic_numbers) - set(self.SUPPORTED_ELEMENTS.keys())
        if unsupported:
            unsupported_names = [f"Z={z}" for z in unsupported]
            raise ValueError(
                f"{name} contains unsupported elements: {unsupported_names}. "
                f"AP-Net only supports: {list(self.SUPPORTED_ELEMENTS.values())}"
            )
    
    def _int_to_onehot(self, arr: np.ndarray) -> np.ndarray:
        """Convert atomic numbers to one-hot encoding."""
        arr2 = np.zeros((arr.shape[0], 6), dtype=np.int64)
        for i, z in enumerate(arr):
            if z > 0:
                arr2[i, self.Z_TO_INDEX[z]] = 1
        return arr2
    
    def _compute_features(
        self,
        coords_a: np.ndarray,
        z_a: np.ndarray,
        coords_b: np.ndarray,
        z_b: np.ndarray,
    ) -> Tuple[np.ndarray, ...]:
        """
        Compute AP-Net features for a dimer.
        
        Returns:
            Tuple of (ZA, ZB, RAB, GA, GB, IA, IB) ready for model input
        """
        self._load_features_module()
        features = self._features_module
        
        NA, NB = len(z_a), len(z_b)
        
        # Generate mu values for ACSF/APSF - MUST match AP-Net training!
        # These are the exact values from AP-Net features.py calculate()
        acsf_mus = np.linspace(0.8, 5.0, self.acsf_nmu)  # Distance shifts
        apsf_mus = np.linspace(-1.0, 1.0, self.apsf_nmu)  # Cosine angle shifts
        
        # Compute atom-centered symmetry functions (per-atom)
        # Shape: [NA, NMU, NZ] and [NB, NMU, NZ]
        GA = features.acsfs(z_a, coords_a, acsf_mus, eta=self.acsf_eta, rc2=self.cutoff)
        GB = features.acsfs(z_b, coords_b, acsf_mus, eta=self.acsf_eta, rc2=self.cutoff)
        
        # Compute atom-pair symmetry functions
        # Shape: [NA, NB, NMU, NZ]
        APSF_A_B = features.apsfs(z_a, coords_a, z_b, coords_b, apsf_mus, 
                                   eta=self.apsf_eta, rc2=self.cutoff)
        # For B->A, need to transpose to match [NA, NB, ...] ordering
        APSF_B_A_raw = features.apsfs(z_b, coords_b, z_a, coords_a, apsf_mus,
                                       eta=self.apsf_eta, rc2=self.cutoff)
        APSF_B_A = np.transpose(APSF_B_A_raw, axes=[1, 0, 2, 3])
        
        # Flatten APSF to [NA*NB, NMU, NZ]
        IA = APSF_A_B.reshape(NA * NB, self.apsf_nmu, 6)
        IB = APSF_B_A.reshape(NA * NB, self.apsf_nmu, 6)
        
        # Compute pairwise distances
        from scipy.spatial import distance_matrix
        dist_matrix = distance_matrix(coords_a, coords_b)
        # Flatten in row-major order: for each atom in A, distances to all atoms in B
        RAB_dist = dist_matrix.flatten()
        RAB = np.stack([RAB_dist, 1.0 / np.maximum(RAB_dist, 0.001)], axis=1)
        
        # Prepare atomic number inputs with one-hot encoding
        ZA_onehot = self._int_to_onehot(z_a)
        ZB_onehot = self._int_to_onehot(z_b)
        ZA_full = np.concatenate([z_a.reshape(-1, 1), ZA_onehot], axis=1).astype(np.float64)
        ZB_full = np.concatenate([z_b.reshape(-1, 1), ZB_onehot], axis=1).astype(np.float64)
        
        # Tile ZA and ZB for pairwise format
        # ZA: each atom in A repeated NB times
        # ZB: all atoms in B repeated NA times
        ZA_tiled = np.tile(ZA_full, (NB, 1))  # [NA*NB, 7]
        ZB_tiled = np.repeat(ZB_full, NA, axis=0)  # [NA*NB, 7]
        
        # Wait - need to check the ordering. Let me match the original code.
        # In util.py get_dataset():
        # za = np.tile(za, (1,ZB[i].shape[0],1))  -> [NA, NB, 7]
        # zb = np.tile(zb, (ZA[i].shape[0],1,1))  -> [NA, NB, 7]
        # Then flatten: za.reshape((-1,) + za.shape[2:]) -> [NA*NB, 7]
        
        # So the ordering is: for each A atom, loop through all B atoms
        ZA_expanded = np.expand_dims(ZA_full, axis=1)  # [NA, 1, 7]
        ZA_expanded = np.tile(ZA_expanded, (1, NB, 1))  # [NA, NB, 7]
        ZA_tiled = ZA_expanded.reshape(-1, 7)  # [NA*NB, 7]
        
        ZB_expanded = np.expand_dims(ZB_full, axis=0)  # [1, NB, 7]
        ZB_expanded = np.tile(ZB_expanded, (NA, 1, 1))  # [NA, NB, 7]
        ZB_tiled = ZB_expanded.reshape(-1, 7)  # [NA*NB, 7]
        
        # Inflate GA and GB for pairwise predictions (using util.inflate pattern)
        # inflate does: tile GA along axis 1 (NB times), then reshape
        GA_expanded = np.expand_dims(GA, 1)  # [NA, 1, NMU, NZ]
        GA_expanded = np.tile(GA_expanded, (1, NB, 1, 1))  # [NA, NB, NMU, NZ]
        GA_inflated = GA_expanded.reshape(NA * NB, self.acsf_nmu, 6)  # [NA*NB, NMU, NZ]
        
        GB_expanded = np.expand_dims(GB, 1)  # [NB, 1, NMU, NZ]
        GB_expanded = np.tile(GB_expanded, (1, NA, 1, 1))  # [NB, NA, NMU, NZ]
        GB_expanded = GB_expanded.transpose(1, 0, 2, 3)  # [NA, NB, NMU, NZ]
        GB_inflated = GB_expanded.reshape(NA * NB, self.acsf_nmu, 6)  # [NA*NB, NMU, NZ]
        
        return ZA_tiled, ZB_tiled, RAB, GA_inflated, GB_inflated, IA, IB
    
    def predict_pairwise_energies(
        self,
        ligand: MoleculeData,
        protein: MoleculeData,
    ) -> List[AtomPairEnergy]:
        """
        Predict interaction energies for all atom pairs between ligand and protein.
        
        Args:
            ligand: Ligand molecule data (coordinates and atomic numbers)
            protein: Protein fragment data (binding site atoms)
            
        Returns:
            List of AtomPairEnergy objects for each atom pair
        """
        # Validate elements
        self._validate_elements(ligand.atomic_numbers, "Ligand")
        self._validate_elements(protein.atomic_numbers, "Protein")
        
        # Load models
        self._lazy_load_models()
        
        # Compute features
        ZA, ZB, RAB, GA, GB, IA, IB = self._compute_features(
            ligand.coordinates, ligand.atomic_numbers,
            protein.coordinates, protein.atomic_numbers
        )
        
        # Predict for each SAPT component
        component_energies = {}
        for component in self.COMPONENTS:
            all_pair_energies = []
            for model in self._models[component]:
                pair_e = model([ZA, ZB, RAB, GA, GB, IA, IB]).numpy().flatten()
                all_pair_energies.append(pair_e)
            component_energies[component] = np.mean(all_pair_energies, axis=0)
        
        # Build AtomPairEnergy objects
        results = []
        NA, NB = len(ligand.atomic_numbers), len(protein.atomic_numbers)
        
        for idx in range(NA * NB):
            # Index mapping: for each atom in A, loop through all atoms in B
            i_a = idx // NB  # Ligand atom index
            i_b = idx % NB   # Protein atom index
            
            elem_a = self.SUPPORTED_ELEMENTS.get(ligand.atomic_numbers[i_a], '?')
            elem_b = self.SUPPORTED_ELEMENTS.get(protein.atomic_numbers[i_b], '?')
            
            pair_energy = AtomPairEnergy(
                atom_idx_a=i_a,
                atom_idx_b=i_b,
                element_a=elem_a,
                element_b=elem_b,
                distance=RAB[idx, 0],
                elst=component_energies['Elst'][idx],
                exch=component_energies['Exch'][idx],
                ind=component_energies['Ind'][idx],
                disp=component_energies['Disp'][idx],
            )
            results.append(pair_energy)
            
        return results
    
    def predict_total_energy(
        self,
        ligand: MoleculeData,
        protein: MoleculeData,
    ) -> Dict[str, float]:
        """
        Predict total interaction energy between ligand and protein.
        
        Returns:
            Dictionary with Elst, Exch, Ind, Disp, and Total energies in kcal/mol
        """
        pair_energies = self.predict_pairwise_energies(ligand, protein)
        
        totals = {
            'Elst': sum(p.elst for p in pair_energies),
            'Exch': sum(p.exch for p in pair_energies),
            'Ind': sum(p.ind for p in pair_energies),
            'Disp': sum(p.disp for p in pair_energies),
        }
        totals['Total'] = sum(totals.values())
        
        return totals
