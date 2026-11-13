# Visualization

Generate publication-quality visualizations of interaction networks as PyMOL scripts.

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
from kinship.visualization import write_dual_pymol

# Analyze structure
analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze("protein.pdb")

# Interaction dashes and residue spheres
paths = write_dual_pymol("network.pml", interactions=result.interactions)
# [visualization/network_occupancy_interactions.pml,
#  visualization/network_occupancy_residues.pml]
```

For the dashes alone, in one file:

```python
from kinship.visualization import export_interactions_to_pymol

export_interactions_to_pymol(result.interactions, "network.pml")
```

### Using in PyMOL

```bash
# In PyMOL command line:
load protein.pdb
@visualization/network_occupancy_interactions.pml
@visualization/network_occupancy_residues.pml
```

Load the prepped PDB instead when KINSHIP assigned chain IDs
(`result.metadata["prepped_pdb"]`).

Contacts are grouped so each set can be toggled on its own:
`Solute_Interactions` (protein, nucleic-acid, and ligand contacts with each
other) and `Water_Interactions` (every contact with a water or water site,
plus the site spheres), both inside `All_Interactions`. In PyMOL,
`disable Water_Interactions` hides the waters and leaves the rest.

### Weighted Networks

For trajectory results, dash radius and sphere size follow occupancy:

```python
# Analyze trajectory
result = analyzer.analyze(topology, trajectory)

# Thicker = higher occupancy; drop contacts below 30% of frames
write_dual_pymol(
    "weighted_network.pml",
    interactions=result.interactions,
    min_score=0.3,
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

Each network writes its own scripts and returns their paths:

```python
paths = watcon.visualize("full_network.pml", color_by_type=True)
# visualization/full_network_watcon_occupancy_{interactions,residues}.pml
```

### Filtered Network

```python
# Export only strong interactions
from kinship.contacts import InteractionType
from kinship.visualization import export_interactions_to_pymol

# Filter result
strong = result.filter_by_type([
    InteractionType.HBOND,
    InteractionType.SALT_BRIDGE,
])

export_interactions_to_pymol(strong.interactions, "strong_contacts.pml")
```

## Conserved Network Visualization

### From KINNetwork

```python
from kinship.kin import KINNetwork

# Analyze and align multiple structures
kin = KINNetwork.from_structures(pdb_files, chain="A")

# Contacts in ≥80% of structures, numbered for protein1
kin.visualize("conserved.pml", structure="protein1", min_conservation=0.8)
# visualization/conserved_kin_conservation_{interactions,residues}.pml

# Every contact
kin.visualize("shared.pml", structure="protein1", min_conservation=0.0)
```

Dash radius and sphere size follow conservation. Contacts that `protein1`
lacks are drawn on its residues at the same MSA columns.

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
from kinship.ligand import LigandInteractionAnalyzer
from kinship.visualization import write_dual_pymol

geometric = ContactAnalyzer().analyze("complex.pdb", ligands=["LIG"])
energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="LIG")
complex_result = geometric.merge(energies.to_contact_result())
write_dual_pymol(
    "results/complex.pml",
    interactions=complex_result.interactions,
    ligand_color_by="total",
)

# Network visualize() methods pass it through as well:
# kif.visualize("results/kif.pml", ligand_color_by="elst")
```

AP-Net contacts use the ligand's own residue number and chain, and each dash
runs between the ligand and protein atoms that formed the contact.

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

## Batch Visualization

### Multiple Structures

```python
from pathlib import Path
from kinship.contacts import ContactAnalyzer
from kinship.visualization import write_dual_pymol

analyzer = ContactAnalyzer(scoring="binary")

pdb_files = Path("structures").glob("*.pdb")
for pdb in pdb_files:
    result = analyzer.analyze(str(pdb))
    paths = write_dual_pymol(pdb.with_suffix(".pml"), interactions=result.interactions)
    print(f"Exported: {paths}")
```

## Next Steps

- [PTP Example](../examples/ptp-analysis.md) - Complete visualization workflow
- [Contact Analysis](contacts.md) - Generate contact data
- [Shared Network](shared-network.md) - Visualize conserved contacts
