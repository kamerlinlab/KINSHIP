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

### From KINNetwork

```python
from kinship.kin import KINNetwork

# Analyze and align multiple structures
kin = KINNetwork.from_structures(pdb_files, chain="A")

# Export conserved contacts
kin.to_pymol(
    structure="protein1",
    output_path="conserved.pml",
    mode="conserved",
    min_conservation=0.8,
)

# Export all shared contacts (in ≥2 structures)
kin.to_pymol(
    structure="protein1",
    output_path="shared.pml",
    mode="full",
)
```

### Custom Conservation Visualization

```python
from kinship.visualization import export_conserved_network_to_pymol

export_conserved_network_to_pymol(
    shared_contacts=kin.shared_contacts(),
    structure="protein1",
    output_path="custom_conserved.pml",
    min_conservation=0.8,
    weighted=True,
)
```

## Ligand Visualization

### Binding Site with SAPT Coloring

`LigandInteractionResult.visualize()` colors the structure by SAPT0 energy, in
the style of F-SAPT figures: one script per component, with each residue and
each ligand heavy atom on the same diverging scale.

```python
from kinship.ligand import LigandInteractionAnalyzer

result = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="LIG")
paths = result.visualize("results/site.pml", scale=5.0)
# results/visualization/site_sapt_{elst,exch,ind,disp,total}.pml
```

| Color | Energy |
|-------|--------|
| Red | `-scale` kcal/mol or below (attractive) |
| Light gray | 0, and everything outside the binding site |
| Blue | `+scale` kcal/mol or above (repulsive) |

- A residue's color is its summed energy with the ligand. No energy threshold
  is applied, so repulsive residues show up blue.
- A ligand atom's color is its summed energy with the protein. Hydrogens carry
  their heavy atom's color and energy.
- Each script's header gives the total for that component.
- The view zooms to the ligand. Residues with an atom within `nearby` Å
  (default 5) are drawn as sticks, without nonpolar hydrogens, and collected
  in the `sapt_nearby` selection.

In PyMOL, load the analyzed PDB and run one script at a time (each recolors the
scene). Pick components with `components=["elst", "total"]`. The ligand
residue number comes from the PDB; pass `ligand_resnum=` when the structure has
more than one residue with that name.

## Combined Network (PP + Ligand)

Dashes for contacts that carry SAPT0 energies can use the same scale with
`ligand_color_by` (`"elst"`, `"exch"`, `"ind"`, `"disp"`, or `"total"`).
Protein contacts keep their type colors.

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import write_dual_pymol

complex_result = ContactAnalyzer().analyze_complex(
    "complex.pdb",
    ligand_resname="LIG",
    ligand_resnum=301,        # the ligand's residue number in complex.pdb
)
write_dual_pymol(
    "results/complex.pml",
    interactions=complex_result.interactions,
    ligand_color_by="total",
)

# Network visualize() methods pass it through as well:
# kif.visualize("results/kif.pml", ligand_color_by="elst")
```

`analyze_complex()` labels the ligand residue 9999 unless `ligand_resnum` is
given, and PyMOL selects ligand atoms by that number, so set it to the number
in the structure you load.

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
