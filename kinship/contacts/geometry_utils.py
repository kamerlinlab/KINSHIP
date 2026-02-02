"""Geometric utility functions for contact analysis."""

import numpy as np

RADIANS_TO_DEGREES = 57.2958


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate the angle in degrees between two vectors.
    
    Args:
        v1: First vector.
        v2: Second vector.
        
    Returns:
        Angle in degrees.
    """
    v1_u = _unit_vector(v1)
    v2_u = _unit_vector(v2)
    angle = np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))
    return angle * RADIANS_TO_DEGREES


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    """Return the unit vector of the input vector."""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def normal_vector_from_3_atoms(atom_positions: np.ndarray) -> np.ndarray:
    """
    Calculate the normal vector to a plane defined by 3 atoms.
    
    Used for aromatic rings and guanidinium groups in pi-pi and cation-pi
    interaction detection.
    
    Args:
        atom_positions: 3x3 array of atom positions.
        
    Returns:
        Normal vector to the plane.
    """
    v1 = atom_positions[2] - atom_positions[0]
    v2 = atom_positions[1] - atom_positions[0]
    return np.cross(v1, v2)


def center_of_mass(positions: np.ndarray, masses: np.ndarray = None) -> np.ndarray:
    """
    Calculate center of mass (or geometric center if masses not provided).
    
    Args:
        positions: Nx3 array of atom positions.
        masses: Optional array of atom masses.
        
    Returns:
        3D coordinates of the center of mass.
    """
    if masses is None:
        return np.mean(positions, axis=0)
    total_mass = np.sum(masses)
    return np.sum(positions * masses[:, np.newaxis], axis=0) / total_mass
