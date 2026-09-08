# Visualization

Generate publication-quality visualizations of interaction networks using PyMOL and ChimeraX.

## Overview

KINSHIP provides visualization exports for:

- Protein-protein interaction networks
- Protein-ligand binding sites
- Conserved vs unique contacts
- Trajectory-weighted networks

## PyMOL Export

### Basic Export

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import export_contact_result_to_pymol

# Analyze structure
analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze("protein.pdb")

# Export to PyMOL script
export_contact_result_to_pymol(
    result,
    "network.pml",
    weighted=False,
)
```

### Using in PyMOL

```bash
# In PyMOL command line:
load protein.pdb
@network.pml
```

### Weighted Networks

For trajectory results, weight edges by occupancy:

```python
# Analyze trajectory
result = analyzer.analyze(topology, trajectory)

# Export with weighted edges (thicker = higher occupancy)
export_contact_result_to_pymol(
    result,
    "weighted_network.pml",
    weighted=True,
)
```

## Color Schemes

### Default Interaction Colors

| Interaction Type | Color |
|-----------------|-------|
| Hydrogen Bond | Blue |
| Salt Bridge | Yellow |
| Hydrophobic | Red |
| π-π Stacking | Green |
| Cation-π | Purple |
| Van der Waals | Gray |

### Custom Colors

```python
from kinship.visualization.pymol_export import INTERACTION_COLORS

# View current colors
print(INTERACTION_COLORS)

# Modify for custom export (in your script)
custom_colors = {
    'hbond': 'cyan',
    'saltbridge': 'magenta',
    'hydrophobic': 'orange',
    'pipi': 'lime',
    'cationpi': 'violet',
    'vdw': 'white',
}
```

## Network Visualization Options

### Full Network

```python
from kinship.visualization import export_network_to_pymol

# Export complete network
export_network_to_pymol(
    network,
    "full_network.pml",
    weighted=True,
    color_by_type=True,
)
```

### Filtered Network

```python
# Export only strong interactions
from kinship.contacts import InteractionType

# Filter result
strong = result.filter_by_type([
    InteractionType.HBOND,
    InteractionType.SALT_BRIDGE,
])

export_contact_result_to_pymol(
    strong,
    "strong_contacts.pml",
)
```

## Conserved Network Visualization

### From SharedNetworkResult

```python
from kinship.kin import SharedNetworkAnalyzer

# Analyze multiple structures
result = SharedNetworkAnalyzer().analyze(pdb_files, min_structures=2)

# Export conserved contacts
result.to_pymol(
    structure="protein1",
    output_path="conserved.pml",
    mode="conserved",
    min_conservation=0.8,
)

# Export all shared contacts
result.to_pymol(
    structure="protein1",
    output_path="shared.pml",
    mode="full",
)
```

### Custom Conservation Visualization

```python
from kinship.visualization import export_conserved_network_to_pymol

export_conserved_network_to_pymol(
    shared_contacts=result.shared_contacts,
    structure="protein1",
    output_path="custom_conserved.pml",
    min_conservation=0.8,
    weighted=True,
)
```

## Ligand Visualization

### Binding Site with SAPT Coloring

```python
def export_binding_site_to_pymol(ligand_result, output_path, 
                                  ligand_resname="LIG", 
                                  min_energy=-0.5,
                                  max_distance=5.0):
    """Export ligand binding site with SAPT-based coloring."""
    
    lines = [
        "# KINSHIP Binding Site Visualization",
        "# Colors based on SAPT energy components:",
        "#   Blue: Electrostatic dominant (H-bonds, salt bridges)",
        "#   Orange: Dispersion dominant (hydrophobic)",
        "#   Cyan: Strong mixed interaction",
        "#   Lightblue: Weaker interaction",
        "",
        f"# Ligand: {ligand_resname}",
        f"# Energy threshold: {min_energy} kcal/mol",
        f"# Distance cutoff: {max_distance} Å",
        "",
    ]
    
    lig_idx = 1
    for ri in ligand_result.residue_interactions:
        # Apply filters
        if ri.total_energy > min_energy:
            continue
        if ri.distance > max_distance:
            continue
        
        # Determine color from SAPT components
        if abs(ri.elst) > abs(ri.disp) and ri.elst < -0.5:
            color = "blue"  # Electrostatic dominant
        elif abs(ri.disp) > abs(ri.elst) and ri.disp < -0.3:
            color = "orange"  # Dispersion dominant
        elif ri.total_energy < -1.0:
            color = "cyan"  # Strong mixed
        else:
            color = "lightblue"  # Weaker
        
        # Get residue number
        res_num = ri.residue_id.split('-')[1]
        
        # Add distance measurement
        lines.append(f"distance lig_{lig_idx}, resn {ligand_resname} and name CZ, "
                    f"resi {res_num} and name CA")
        lines.append(f"set dash_radius, 0.15, lig_{lig_idx}")
        lines.append(f"set dash_color, {color}, lig_{lig_idx}")
        lig_idx += 1
    
    # Finalize
    lines.extend([
        "",
        "# Group and style",
        "group Ligand_Contacts, lig_*",
        "set dash_gap, 0.0, Ligand_Contacts",
        "hide labels, Ligand_Contacts",
        "",
        "# Show ligand",
        f"show sticks, resn {ligand_resname}",
        f"color yellow, resn {ligand_resname}",
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"PyMOL script saved to: {output_path}")
```

## Combined Network (PP + Ligand)

```python
def export_full_network_with_ligand(
    pp_result,
    pl_result,
    output_path,
    ligand_resname="LIG",
    min_ligand_energy=-0.5,
    max_ligand_distance=5.0,
    binding_site_only=True,
):
    """Export combined protein-protein and protein-ligand network."""
    
    from kinship.visualization.pymol_export import (
        _generate_pymol_header,
        _get_color,
    )
    
    lines = [_generate_pymol_header()]
    lines.append("# Full Network: PP + Protein-Ligand\n")
    
    # Identify binding site residues
    binding_site = set()
    if pl_result and binding_site_only:
        for ri in pl_result.residue_interactions:
            if ri.distance <= max_ligand_distance:
                res_num = int(ri.residue_id.split('-')[1])
                binding_site.add(res_num)
    
    # Protein-protein contacts
    pp_idx = 1
    for interaction in pp_result.interactions:
        # Filter to binding site if requested
        if binding_site_only and binding_site:
            if (interaction.endpoint1.number not in binding_site and 
                interaction.endpoint2.number not in binding_site):
                continue
        
        color = _get_color(interaction.interaction_type.to_string())
        lines.append(f"distance pp_{pp_idx}, "
                    f"resi {interaction.endpoint1.number} and name CA, "
                    f"resi {interaction.endpoint2.number} and name CA")
        lines.append(f"set dash_color, {color}, pp_{pp_idx}")
        pp_idx += 1
    
    # Protein-ligand contacts (add similar code as above)
    # ...
    
    # Save
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
```

## PyMOL Styling Tips

### Publication-Ready Settings

Add these to your PyMOL scripts:

```python
publication_setup = """
# Publication settings
bg_color white
set ray_opaque_background, 0
set antialias, 2
set ray_shadows, 0
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 0

# Interaction display
set dash_gap, 0.0
set dash_round_ends, on
hide labels

# Protein display
show cartoon
set cartoon_color, gray80
"""
```

### Color-blind Friendly Palette

```python
colorblind_colors = {
    'hbond': 'blue',
    'saltbridge': 'marine',  # Darker blue
    'hydrophobic': 'orange',
    'pipi': 'forest',  # Dark green
    'cationpi': 'violet',
    'vdw': 'gray50',
}
```

## ChimeraX Export

### Basic ChimeraX Script

```python
def export_to_chimerax(result, output_path):
    """Export interaction network to ChimeraX script."""
    
    lines = [
        "# KINSHIP Network for ChimeraX",
        "",
    ]
    
    for i, interaction in enumerate(result.interactions):
        # ChimeraX distance command
        lines.append(
            f"distance #1:{interaction.endpoint1.number}@CA "
            f"#1:{interaction.endpoint2.number}@CA"
        )
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
```

## Batch Visualization

### Multiple Structures

```python
from pathlib import Path
from kinship.contacts import ContactAnalyzer
from kinship.visualization import export_contact_result_to_pymol

analyzer = ContactAnalyzer(scoring="binary")

pdb_files = Path("structures").glob("*.pdb")
for pdb in pdb_files:
    result = analyzer.analyze(str(pdb))
    output = pdb.with_suffix(".pml")
    export_contact_result_to_pymol(result, str(output))
    print(f"Exported: {output}")
```

## Next Steps

- [PTP Example](../examples/ptp-analysis.md) - Complete visualization workflow
- [Contact Analysis](contacts.md) - Generate contact data
- [Shared Network](shared-network.md) - Visualize conserved contacts
