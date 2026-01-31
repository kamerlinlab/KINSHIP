"""Utility functions for KINSHIP."""

from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

from kinship.core.interaction_network import Interaction


def parse_residue_id(residue_id: str) -> Tuple[str, int, str]:
    """
    Parse residue identifier string.
    
    Args:
        residue_id: Residue identifier in format "ResName-ResNum-Chain"
    
    Returns:
        Tuple of (residue_name, residue_number, chain)
    """
    parts = residue_id.split('-')
    if len(parts) != 3:
        raise ValueError(f"Invalid residue ID format: {residue_id}")
    
    res_name = parts[0]
    res_num = int(parts[1])
    chain = parts[2]
    
    return res_name, res_num, chain


def create_interaction(residue1: str,
                      residue2: str,
                      interaction_type: str,
                      distance: float,
                      **kwargs) -> Interaction:
    """
    Helper function to create an Interaction object.
    
    Args:
        residue1: First residue identifier
        residue2: Second residue identifier
        interaction_type: Type of interaction
        distance: Distance between residues
        **kwargs: Additional parameters (frequency, energy, metadata)
    
    Returns:
        Interaction object
    """
    return Interaction(
        residue1=residue1,
        residue2=residue2,
        interaction_type=interaction_type,
        distance=distance,
        frequency=kwargs.get('frequency', 1.0),
        energy=kwargs.get('energy', None),
        metadata=kwargs.get('metadata', {})
    )


def load_interactions_from_dataframe(df: pd.DataFrame) -> List[Interaction]:
    """
    Load interactions from a pandas DataFrame.
    
    Args:
        df: DataFrame with columns: residue1, residue2, interaction_type, distance
           Optional columns: frequency, energy
    
    Returns:
        List of Interaction objects
    """
    interactions = []
    
    required_cols = ['residue1', 'residue2', 'interaction_type', 'distance']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame")
    
    for _, row in df.iterrows():
        interaction = Interaction(
            residue1=str(row['residue1']),
            residue2=str(row['residue2']),
            interaction_type=str(row['interaction_type']),
            distance=float(row['distance']),
            frequency=float(row.get('frequency', 1.0)),
            energy=float(row['energy']) if 'energy' in row and pd.notna(row['energy']) else None,
            metadata={}
        )
        interactions.append(interaction)
    
    return interactions


def save_interactions_to_csv(interactions: List[Interaction], 
                             output_path: str) -> None:
    """
    Save interactions to a CSV file.
    
    Args:
        interactions: List of Interaction objects
        output_path: Path to output CSV file
    """
    data = []
    for interaction in interactions:
        data.append({
            'residue1': interaction.residue1,
            'residue2': interaction.residue2,
            'interaction_type': interaction.interaction_type,
            'distance': interaction.distance,
            'frequency': interaction.frequency,
            'energy': interaction.energy,
        })
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)


def calculate_distance_matrix(interactions: List[Interaction]) -> pd.DataFrame:
    """
    Calculate distance matrix from interactions.
    
    Args:
        interactions: List of Interaction objects
    
    Returns:
        DataFrame with pairwise distances
    """
    # Get unique residues
    residues = set()
    for interaction in interactions:
        residues.add(interaction.residue1)
        residues.add(interaction.residue2)
    
    residues = sorted(list(residues))
    n = len(residues)
    
    # Initialize distance matrix with inf
    dist_matrix = np.full((n, n), np.inf)
    np.fill_diagonal(dist_matrix, 0)
    
    # Fill in distances
    residue_to_idx = {res: i for i, res in enumerate(residues)}
    
    for interaction in interactions:
        i = residue_to_idx[interaction.residue1]
        j = residue_to_idx[interaction.residue2]
        
        # Use minimum distance if multiple interactions between same residues
        dist_matrix[i, j] = min(dist_matrix[i, j], interaction.distance)
        dist_matrix[j, i] = dist_matrix[i, j]
    
    return pd.DataFrame(dist_matrix, index=residues, columns=residues)


def filter_interactions_by_type(interactions: List[Interaction],
                                interaction_types: List[str]) -> List[Interaction]:
    """
    Filter interactions by type.
    
    Args:
        interactions: List of Interaction objects
        interaction_types: List of interaction types to keep
    
    Returns:
        Filtered list of interactions
    """
    return [i for i in interactions if i.interaction_type in interaction_types]


def get_interaction_statistics(interactions: List[Interaction]) -> Dict[str, Any]:
    """
    Calculate statistics for a list of interactions.
    
    Args:
        interactions: List of Interaction objects
    
    Returns:
        Dictionary with statistics
    """
    if not interactions:
        return {
            'total_interactions': 0,
            'unique_residues': 0,
            'interaction_types': {},
            'avg_distance': 0,
            'avg_frequency': 0,
        }
    
    # Count interaction types
    type_counts = {}
    for interaction in interactions:
        type_counts[interaction.interaction_type] = type_counts.get(interaction.interaction_type, 0) + 1
    
    # Get unique residues
    residues = set()
    for interaction in interactions:
        residues.add(interaction.residue1)
        residues.add(interaction.residue2)
    
    # Calculate averages
    distances = [i.distance for i in interactions]
    frequencies = [i.frequency for i in interactions]
    
    return {
        'total_interactions': len(interactions),
        'unique_residues': len(residues),
        'interaction_types': type_counts,
        'avg_distance': np.mean(distances),
        'std_distance': np.std(distances),
        'avg_frequency': np.mean(frequencies),
        'std_frequency': np.std(frequencies),
    }
