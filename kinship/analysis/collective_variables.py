"""
Collective variable extraction utilities for KINSHIP.

Provides helper functions to extract collective variables (CVs) from 
MD trajectories using MDAnalysis. These CVs can be used as target 
variables for regression analysis to identify interactions that 
correlate with conformational changes.

Eliminates the need for separate target files - CVs are computed 
directly from the trajectory.
"""

from typing import Optional, Union, Callable
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.core.groups import AtomGroup
from MDAnalysis.analysis import rms, distances


def extract_rmsd(
    universe: Universe,
    reference: Optional[Union[Universe, AtomGroup]] = None,
    selection: str = "protein and name CA",
    superposition: bool = True,
) -> np.ndarray:
    """
    Extract RMSD values for each frame of a trajectory.
    
    Args:
        universe: MDAnalysis Universe with trajectory loaded.
        reference: Reference structure for RMSD calculation.
                  Can be a Universe or AtomGroup. If None, uses 
                  the first frame of the trajectory.
        selection: Atom selection string for RMSD calculation.
                  Default is C-alpha atoms of protein.
        superposition: Whether to perform superposition before RMSD.
                      Default is True.
    
    Returns:
        1D numpy array of RMSD values, one per frame.
        
    Example:
        >>> from MDAnalysis import Universe
        >>> from kinship.analysis.collective_variables import extract_rmsd
        >>> u = Universe("topology.prmtop", "trajectory.dcd")
        >>> rmsd = extract_rmsd(u, selection="protein and name CA")
        >>> print(f"RMSD range: {rmsd.min():.2f} - {rmsd.max():.2f} Å")
    """
    mobile = universe.select_atoms(selection)
    
    # Set up reference
    if reference is None:
        # Use first frame as reference
        universe.trajectory[0]
        ref_positions = mobile.positions.copy()
    elif isinstance(reference, Universe):
        ref_atoms = reference.select_atoms(selection)
        ref_positions = ref_atoms.positions.copy()
    else:
        # Assume it's an AtomGroup
        ref_positions = reference.positions.copy()
    
    rmsd_values = []
    
    for ts in universe.trajectory:
        if superposition:
            # Perform superposition and calculate RMSD
            rmsd_val = rms.rmsd(
                mobile.positions,
                ref_positions,
                superposition=True
            )
        else:
            # Just calculate RMSD without superposition
            rmsd_val = rms.rmsd(
                mobile.positions,
                ref_positions,
                superposition=False
            )
        rmsd_values.append(rmsd_val)
    
    return np.array(rmsd_values)


def extract_distance(
    universe: Universe,
    selection1: str,
    selection2: str,
    use_center_of_mass: bool = True,
) -> np.ndarray:
    """
    Extract distance between two selections for each frame.
    
    Useful for monitoring domain-domain distances, active site 
    opening/closing, or any other distance-based CV.
    
    Args:
        universe: MDAnalysis Universe with trajectory loaded.
        selection1: First atom selection string.
        selection2: Second atom selection string.
        use_center_of_mass: If True, calculate distance between 
                           centers of mass. If False, uses first 
                           atom of each selection.
    
    Returns:
        1D numpy array of distances, one per frame.
        
    Example:
        >>> dist = extract_distance(
        ...     universe,
        ...     selection1="resid 50 and name CA",
        ...     selection2="resid 150 and name CA",
        ...     use_center_of_mass=False
        ... )
    """
    group1 = universe.select_atoms(selection1)
    group2 = universe.select_atoms(selection2)
    
    if len(group1) == 0:
        raise ValueError(f"Selection1 '{selection1}' matched no atoms")
    if len(group2) == 0:
        raise ValueError(f"Selection2 '{selection2}' matched no atoms")
    
    distances_values = []
    
    for ts in universe.trajectory:
        if use_center_of_mass:
            pos1 = group1.center_of_mass()
            pos2 = group2.center_of_mass()
        else:
            pos1 = group1.positions[0]
            pos2 = group2.positions[0]
        
        dist = np.linalg.norm(pos2 - pos1)
        distances_values.append(dist)
    
    return np.array(distances_values)


def extract_angle(
    universe: Universe,
    selection1: str,
    selection2: str,
    selection3: str,
    use_center_of_mass: bool = True,
) -> np.ndarray:
    """
    Extract angle between three selections for each frame.
    
    The angle is calculated at selection2 (the vertex).
    
    Args:
        universe: MDAnalysis Universe with trajectory loaded.
        selection1: First atom selection (end point 1).
        selection2: Second atom selection (vertex).
        selection3: Third atom selection (end point 2).
        use_center_of_mass: If True, use centers of mass.
    
    Returns:
        1D numpy array of angles in degrees, one per frame.
        
    Example:
        >>> angle = extract_angle(
        ...     universe,
        ...     selection1="resid 10 and name CA",
        ...     selection2="resid 50 and name CA", 
        ...     selection3="resid 90 and name CA"
        ... )
    """
    group1 = universe.select_atoms(selection1)
    group2 = universe.select_atoms(selection2)
    group3 = universe.select_atoms(selection3)
    
    for sel, grp in [(selection1, group1), (selection2, group2), (selection3, group3)]:
        if len(grp) == 0:
            raise ValueError(f"Selection '{sel}' matched no atoms")
    
    angles = []
    
    for ts in universe.trajectory:
        if use_center_of_mass:
            pos1 = group1.center_of_mass()
            pos2 = group2.center_of_mass()
            pos3 = group3.center_of_mass()
        else:
            pos1 = group1.positions[0]
            pos2 = group2.positions[0]
            pos3 = group3.positions[0]
        
        # Calculate vectors
        v1 = pos1 - pos2
        v2 = pos3 - pos2
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        # Clamp to avoid numerical issues with arccos
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))
        angles.append(angle)
    
    return np.array(angles)


def extract_dihedral(
    universe: Universe,
    selection1: str,
    selection2: str,
    selection3: str,
    selection4: str,
    use_center_of_mass: bool = False,
) -> np.ndarray:
    """
    Extract dihedral angle between four selections for each frame.
    
    Args:
        universe: MDAnalysis Universe with trajectory loaded.
        selection1: Atom selection for the first point.
        selection2: Atom selection for the second point.
        selection3: Atom selection for the third point.
        selection4: Atom selection for the fourth point.
        use_center_of_mass: If True, use centers of mass. 
                           Default False (usually want specific atoms).
    
    Returns:
        1D numpy array of dihedral angles in degrees (-180 to 180), 
        one per frame.
        
    Example:
        >>> # Backbone phi angle
        >>> phi = extract_dihedral(
        ...     universe,
        ...     selection1="resid 49 and name C",
        ...     selection2="resid 50 and name N",
        ...     selection3="resid 50 and name CA",
        ...     selection4="resid 50 and name C"
        ... )
    """
    groups = [
        universe.select_atoms(selection1),
        universe.select_atoms(selection2),
        universe.select_atoms(selection3),
        universe.select_atoms(selection4),
    ]
    selections = [selection1, selection2, selection3, selection4]
    
    for sel, grp in zip(selections, groups):
        if len(grp) == 0:
            raise ValueError(f"Selection '{sel}' matched no atoms")
    
    dihedrals = []
    
    for ts in universe.trajectory:
        if use_center_of_mass:
            positions = [g.center_of_mass() for g in groups]
        else:
            positions = [g.positions[0] for g in groups]
        
        p1, p2, p3, p4 = positions
        
        # Calculate dihedral using the standard formula
        b1 = p2 - p1
        b2 = p3 - p2
        b3 = p4 - p3
        
        # Normal vectors to planes
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)
        
        # Normalize
        n1 = n1 / np.linalg.norm(n1)
        n2 = n2 / np.linalg.norm(n2)
        
        # Calculate dihedral
        m1 = np.cross(n1, b2 / np.linalg.norm(b2))
        x = np.dot(n1, n2)
        y = np.dot(m1, n2)
        
        dihedral = np.degrees(np.arctan2(y, x))
        dihedrals.append(dihedral)
    
    return np.array(dihedrals)


def extract_radius_of_gyration(
    universe: Universe,
    selection: str = "protein",
) -> np.ndarray:
    """
    Extract radius of gyration for each frame.
    
    Useful for monitoring protein compactness/unfolding.
    
    Args:
        universe: MDAnalysis Universe with trajectory loaded.
        selection: Atom selection string. Default is "protein".
    
    Returns:
        1D numpy array of radius of gyration values, one per frame.
        
    Example:
        >>> rog = extract_radius_of_gyration(universe, selection="protein")
        >>> print(f"Compactness range: {rog.min():.2f} - {rog.max():.2f} Å")
    """
    group = universe.select_atoms(selection)
    
    if len(group) == 0:
        raise ValueError(f"Selection '{selection}' matched no atoms")
    
    rog_values = []
    
    for ts in universe.trajectory:
        rog = group.radius_of_gyration()
        rog_values.append(rog)
    
    return np.array(rog_values)


def extract_custom(
    universe: Universe,
    extractor_func: Callable[[Universe], float],
) -> np.ndarray:
    """
    Extract a custom collective variable using a user-defined function.
    
    This provides flexibility for any CV that MDAnalysis can compute.
    
    Args:
        universe: MDAnalysis Universe with trajectory loaded.
        extractor_func: A function that takes a Universe and returns 
                       a float value for the current frame.
    
    Returns:
        1D numpy array of extracted values, one per frame.
        
    Example:
        >>> def my_cv(u):
        ...     # Custom calculation on current frame
        ...     return u.select_atoms("protein").center_of_mass()[2]  # Z-coord
        >>> z_com = extract_custom(universe, my_cv)
    """
    values = []
    
    for ts in universe.trajectory:
        value = extractor_func(universe)
        values.append(value)
    
    return np.array(values)


def normalize_cv(values: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normalize collective variable values.
    
    Args:
        values: 1D array of CV values.
        method: Normalization method.
                - "minmax": Scale to [0, 1] range
                - "zscore": Standardize to mean=0, std=1
    
    Returns:
        Normalized array.
    """
    if method == "minmax":
        min_val = values.min()
        max_val = values.max()
        if max_val - min_val == 0:
            return np.zeros_like(values)
        return (values - min_val) / (max_val - min_val)
    
    elif method == "zscore":
        mean = values.mean()
        std = values.std()
        if std == 0:
            return np.zeros_like(values)
        return (values - mean) / std
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
