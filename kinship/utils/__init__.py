"""Utility functions for KINSHIP."""

from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType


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


def create_interaction(res1_name: str,
                      res1_num: int,
                      res2_name: str,
                      res2_num: int,
                      interaction_type: str,
                      distance: float,
                      **kwargs) -> Interaction:
    """
    Helper function to create an Interaction object.
    
    Args:
        res1_name, res1_num: First residue name and number
        res2_name, res2_num: Second residue name and number
        interaction_type: Type of interaction
        distance: Distance between residues
        **kwargs: Additional parameters (occupancy, chain1, chain2, metadata)
    
    Returns:
        Interaction object
    """
    return Interaction(
        res1_name=res1_name,
        res1_num=res1_num,
        res2_name=res2_name,
        res2_num=res2_num,
        interaction_type=InteractionType.from_string(interaction_type),
        distance=distance,
        occupancy=kwargs.get('occupancy', 1.0),
        chain1=kwargs.get('chain1', ''),
        chain2=kwargs.get('chain2', ''),
        metadata=kwargs.get('metadata', {}),
    )


def load_interactions_from_dataframe(df: pd.DataFrame) -> List[Interaction]:
    """
    Load interactions from a pandas DataFrame.
    
    Args:
          df: DataFrame with columns: res1_name, res1_num, res2_name, res2_num,
              interaction_type, distance. Optional columns: occupancy, chain1, chain2.
    
    Returns:
        List of Interaction objects
    """
    interactions = []
    
    required_cols = [
        'res1_name', 'res1_num', 'res2_name', 'res2_num',
        'interaction_type', 'distance',
    ]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame")
    
    for _, row in df.iterrows():
        interaction = Interaction(
            res1_name=str(row['res1_name']),
            res1_num=int(row['res1_num']),
            res2_name=str(row['res2_name']),
            res2_num=int(row['res2_num']),
            interaction_type=InteractionType.from_string(str(row['interaction_type'])),
            distance=float(row['distance']),
            occupancy=float(row.get('occupancy', 1.0)),
            chain1=str(row.get('chain1', '')),
            chain2=str(row.get('chain2', '')),
            metadata={'energy': float(row['energy'])} if 'energy' in row and pd.notna(row['energy']) else {},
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
            'res1_name': interaction.res1_name,
            'res1_num': interaction.res1_num,
            'res2_name': interaction.res2_name,
            'res2_num': interaction.res2_num,
            'interaction_type': interaction.interaction_type.to_string(),
            'distance': interaction.distance,
            'occupancy': interaction.occupancy,
            'chain1': interaction.chain1,
            'chain2': interaction.chain2,
            'energy': interaction.metadata.get('energy'),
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
        residues.add(f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}")
        residues.add(f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}")
    
    residues = sorted(list(residues))
    n = len(residues)
    
    # Initialize distance matrix with inf
    dist_matrix = np.full((n, n), np.inf)
    np.fill_diagonal(dist_matrix, 0)
    
    # Fill in distances
    residue_to_idx = {res: i for i, res in enumerate(residues)}
    
    for interaction in interactions:
        i = residue_to_idx[f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}"]
        j = residue_to_idx[f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}"]
        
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
        residues.add(f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}")
        residues.add(f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}")
    
    # Calculate averages
    distances = [i.distance for i in interactions]
    frequencies = [i.occupancy for i in interactions]
    
    return {
        'total_interactions': len(interactions),
        'unique_residues': len(residues),
        'interaction_types': type_counts,
        'avg_distance': np.mean(distances),
        'std_distance': np.std(distances),
        'avg_frequency': np.mean(frequencies),
        'std_frequency': np.std(frequencies),
    }
