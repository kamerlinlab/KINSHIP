"""
PyMOL visualization export for KINSHIP.

Provides functions to export interaction networks to PyMOL-compatible
scripts for 3D visualization.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union


# Interaction type color mapping
INTERACTION_COLORS = {
    'hbond': 'blue',
    'salt_bridge': 'yellow',
    'saltbridge': 'yellow',  # No underscore variant
    'saltbr': 'yellow',
    'hydrophobic': 'red',
    'pi_pi': 'green',
    'pipi': 'green',
    'cation_pi': 'purple',
    'cationpi': 'purple',
    'vdw': 'gray',
    'other': 'white',
    'unknown': 'white',
}


def _get_color(interaction_type: str) -> str:
    """Get PyMOL color for an interaction type."""
    return INTERACTION_COLORS.get(interaction_type.lower(), 'red')


def _rescale_scores(
    scores: Dict[Tuple[int, int], float],
    new_max: float = 0.3,
    new_min: float = 0.05,
) -> Dict[Tuple[int, int], float]:
    """
    Rescale scores to a range suitable for PyMOL visualization.
    
    Args:
        scores: Dict mapping (res1, res2) to score.
        new_max: Maximum value after rescaling.
        new_min: Minimum value after rescaling.
    
    Returns:
        Rescaled scores dict.
    """
    if not scores:
        return {}
    
    values = list(scores.values())
    old_max = max(values)
    old_min = min(values)
    
    if old_max == old_min:
        # All same value, use midpoint
        mid = (new_max + new_min) / 2
        return {k: mid for k in scores}
    
    rescaled = {}
    for key, value in scores.items():
        # Linear rescaling
        scaled = new_min + (value - old_min) * (new_max - new_min) / (old_max - old_min)
        rescaled[key] = round(scaled, 4)
    
    return rescaled


def _generate_pymol_header() -> str:
    """Generate standard PyMOL script header."""
    header = "# KINSHIP Network Visualization Script\n"
    header += "# To use this script:\n"
    header += "# 1. Load your PDB file in PyMOL\n"
    header += "# 2. Run: @filename.pml in the PyMOL command line\n"
    header += "# 3. Make sure this file is in the same directory as the PDB\n"
    header += "#\n"
    header += "# Visualization suggestions (uncomment to use):\n"
    header += "# bg_color white\n"
    header += "# set cartoon_color, grey90\n"
    header += "# set ray_opaque_background, 0\n"
    header += "# set antialias, 2\n"
    header += "# set ray_shadows, 0\n"
    header += "\n"
    return header


def export_network_to_pymol(
    contacts: List[Dict],
    output_path: str,
    weighted: bool = True,
    uniform_radius: float = 0.15,
    min_radius: float = 0.05,
    max_radius: float = 0.3,
    color_by_type: bool = True,
    default_color: str = "red",
) -> None:
    """
    Export an interaction network to a PyMOL script.
    
    Args:
        contacts: List of contact dicts with 'res1', 'res2', 'type', 
                 and optionally 'conservation_score' or 'weight'.
        output_path: Path to save the PyMOL script.
        weighted: If True, vary edge thickness by weight/conservation.
                 If False, use uniform thickness.
        uniform_radius: Radius to use when weighted=False.
        min_radius: Minimum radius when weighted=True.
        max_radius: Maximum radius when weighted=True.
        color_by_type: If True, color edges by interaction type.
        default_color: Color to use if color_by_type=False.
    
    Example:
        >>> contacts = [
        ...     {'res1': 10, 'res2': 50, 'type': 'hbond', 'conservation_score': 1.0},
        ...     {'res1': 20, 'res2': 60, 'type': 'vdw', 'conservation_score': 0.5},
        ... ]
        >>> export_network_to_pymol(contacts, "network.pml", weighted=True)
    """
    if not contacts:
        print(f"Warning: No contacts to export")
        return
    
    # Build score dict if weighted
    if weighted:
        scores = {}
        for c in contacts:
            key = (c['res1'], c['res2'])
            # Try conservation_score first, then weight, then default to 1
            score = c.get('conservation_score', c.get('weight', 1.0))
            scores[key] = score
        
        # Rescale scores to radii
        radii = _rescale_scores(scores, new_max=max_radius, new_min=min_radius)
    
    # Generate script
    script = _generate_pymol_header()
    
    for i, contact in enumerate(contacts, start=1):
        res1 = contact['res1']
        res2 = contact['res2']
        int_type = contact.get('type', 'unknown')
        
        # Determine radius
        if weighted:
            radius = radii.get((res1, res2), uniform_radius)
        else:
            radius = uniform_radius
        
        # Determine color
        if color_by_type:
            color = _get_color(int_type)
        else:
            color = default_color
        
        # Generate PyMOL commands
        script += f"distance interaction{i}, resid {res1} and name CA, resid {res2} and name CA\n"
        script += f"set dash_radius, {radius}, interaction{i}\n"
        script += f"set dash_color, {color}, interaction{i}\n"
    
    # Group all interactions
    script += "\n# Group all interactions for easy manipulation\n"
    script += "group All_Interactions, interaction*\n"
    script += "set dash_gap, 0.00, All_Interactions\n"
    script += "set dash_round_ends, on, All_Interactions\n"
    script += "hide labels\n"
    
    # Add legend comment
    script += "\n# Color Legend:\n"
    for int_type, color in INTERACTION_COLORS.items():
        script += f"#   {int_type}: {color}\n"
    
    # Save file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write(script)
    
    print(f"PyMOL script saved to: {output_path}")


def export_conserved_network_to_pymol(
    shared_contacts: List,  # List[SharedContact]
    structure: str,
    output_path: str,
    min_conservation: float = 0.8,
    weighted: bool = False,
    **kwargs,
) -> None:
    """
    Export highly conserved contacts to PyMOL.
    
    Args:
        shared_contacts: List of SharedContact objects.
        structure: Structure name to project contacts onto.
        output_path: Path to save the PyMOL script.
        min_conservation: Minimum conservation score to include.
        weighted: If True, vary thickness by conservation.
        **kwargs: Additional arguments passed to export_network_to_pymol.
    """
    # Filter by conservation
    conserved = [c for c in shared_contacts if c.conservation_score >= min_conservation]
    
    # Project to structure
    contacts = []
    for contact in conserved:
        if structure in contact.pdb_positions:
            res1, res2 = contact.pdb_positions[structure]
            contacts.append({
                'res1': res1,
                'res2': res2,
                'type': contact.interaction_types.get(structure, contact.get_dominant_type()),
                'conservation_score': contact.conservation_score,
            })
    
    if not contacts:
        print(f"Warning: No conserved contacts found for structure '{structure}'")
        return
    
    export_network_to_pymol(
        contacts=contacts,
        output_path=output_path,
        weighted=weighted,
        **kwargs,
    )


def export_full_network_to_pymol(
    shared_contacts: List,  # List[SharedContact]
    structure: str,
    output_path: str,
    **kwargs,
) -> None:
    """
    Export full shared network with conservation-weighted edges.
    
    Args:
        shared_contacts: List of SharedContact objects.
        structure: Structure name to project contacts onto.
        output_path: Path to save the PyMOL script.
        **kwargs: Additional arguments passed to export_network_to_pymol.
    """
    # Project all shared contacts to structure
    contacts = []
    for contact in shared_contacts:
        if structure in contact.pdb_positions:
            res1, res2 = contact.pdb_positions[structure]
            contacts.append({
                'res1': res1,
                'res2': res2,
                'type': contact.interaction_types.get(structure, contact.get_dominant_type()),
                'conservation_score': contact.conservation_score,
            })
    
    if not contacts:
        print(f"Warning: No shared contacts found for structure '{structure}'")
        return
    
    # Default to weighted for full network
    kwargs.setdefault('weighted', True)
    
    export_network_to_pymol(
        contacts=contacts,
        output_path=output_path,
        **kwargs,
    )


def export_contact_result_to_pymol(
    contact_result,  # ContactResult
    output_path: str,
    weighted: bool = False,
    use_occupancy: bool = True,
    **kwargs,
) -> None:
    """
    Export a ContactResult to PyMOL.
    
    Args:
        contact_result: ContactResult object from ContactAnalyzer.
        output_path: Path to save the PyMOL script.
        weighted: If True, vary thickness by occupancy/score.
        use_occupancy: If True and weighted, use occupancy as weight.
        **kwargs: Additional arguments passed to export_network_to_pymol.
    """
    contacts = []
    
    if use_occupancy and contact_result.scores is not None:
        occupancies = contact_result.get_occupancies()
    else:
        occupancies = {}
    
    for interaction in contact_result.interactions:
        contact_dict = {
            'res1': interaction.res1_num,
            'res2': interaction.res2_num,
            'type': interaction.interaction_type.to_string(),
        }
        
        if weighted:
            label = interaction.to_string()
            contact_dict['weight'] = occupancies.get(label, interaction.occupancy)
        
        contacts.append(contact_dict)
    
    export_network_to_pymol(
        contacts=contacts,
        output_path=output_path,
        weighted=weighted,
        **kwargs,
    )
