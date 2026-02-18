# Ligand Interaction Analysis

Analyze protein-ligand interactions using AP-Net SAPT0 energy decomposition.

## Overview

The ligand module provides detailed protein-ligand interaction analysis:

- **AP-Net Predictions**: Machine learning-based SAPT0 energy decomposition
- **Energy Components**: Electrostatic, exchange, induction, dispersion
- **Interaction Classification**: Automatic type assignment based on energy profile
- **Binding Site Analysis**: Identify key residues in the binding site

## Basic Workflow

### Analyzing a Complex

```python
from pathlib import Path
from kinship.ligand import LigandInteractionAnalyzer

# Path to AP-Net models
models_dir = Path("kinship/ligand/apnet_models")

# Create analyzer
analyzer = LigandInteractionAnalyzer(
    apnet_model_dir=models_dir,
    distance_cutoff=8.0,
    energy_threshold=-0.1,
)

# Analyze protein-ligand complex
result = analyzer.analyze_pdb(
    pdb_path="complex.pdb",
    ligand_resname="LIG",
    protein_chain="A",
    binding_site_radius=6.0,
)

# View results
print(f"Total energy: {result.total_energy:.2f} kcal/mol")
print(f"Residues in binding site: {len(result.residue_interactions)}")
```

## LigandInteractionAnalyzer

### Configuration

```python
from kinship.ligand import LigandInteractionAnalyzer

analyzer = LigandInteractionAnalyzer(
    apnet_model_dir="path/to/apnet_models",
    classifier=None,  # Use default classifier
    distance_cutoff=8.0,  # Maximum interaction distance (Å)
    energy_threshold=-0.1,  # Minimum energy for detection (kcal/mol)
)
```

### Analysis Parameters

```python
result = analyzer.analyze_pdb(
    pdb_path="complex.pdb",
    ligand_resname="PTR",      # Ligand residue name
    protein_chain="A",         # Protein chain ID
    binding_site_radius=6.0,   # Radius around ligand (Å)
    ligand_name=None,          # Optional name override
    protein_name=None,         # Optional name override
    keep_atom_pairs=False,     # Store raw atom-pair data
)
```

## LigandInteractionResult

### Energy Components

```python
# Total interaction energy
print(f"Total: {result.total_energy:.2f} kcal/mol")

# Energy breakdown
print(f"Electrostatic: {result.total_elst:.2f} kcal/mol")
print(f"Exchange: {result.total_exch:.2f} kcal/mol")
print(f"Induction: {result.total_ind:.2f} kcal/mol")
print(f"Dispersion: {result.total_disp:.2f} kcal/mol")
```

### Residue-Level Interactions

```python
# Iterate over interacting residues
for ri in result.residue_interactions:
    print(f"{ri.residue_id}:")
    print(f"  Type: {ri.interaction_type.to_string()}")
    print(f"  Distance: {ri.distance:.2f} Å")
    print(f"  Energy: {ri.total_energy:.2f} kcal/mol")
    print(f"  Components: Elst={ri.elst:.2f}, Exch={ri.exch:.2f}, "
          f"Ind={ri.ind:.2f}, Disp={ri.disp:.2f}")
```

### Filtering Interactions

```python
# Get top interactions by energy
top_10 = result.get_top_interactions(n=10, by='total_energy')

# Filter by interaction type
from kinship.contacts import InteractionType
hbonds = result.get_interactions_by_type(InteractionType.HBOND)

# Filter by distance
close_contacts = [ri for ri in result.residue_interactions 
                  if ri.distance <= 4.0]
```

## SAPT Energy Components

AP-Net predicts SAPT0 energy decomposition:

| Component | Physical Meaning |
|-----------|-----------------|
| **Electrostatic** | Coulomb interaction between charge distributions |
| **Exchange** | Pauli repulsion from electron overlap |
| **Induction** | Polarization and charge transfer |
| **Dispersion** | London dispersion (van der Waals attraction) |

### Interpreting Energy Profiles

```python
# Example: Analyzing interaction character
for ri in result.residue_interactions[:5]:
    # Determine dominant component
    attractive = {
        'elst': ri.elst if ri.elst < 0 else 0,
        'ind': ri.ind if ri.ind < 0 else 0,
        'disp': ri.disp if ri.disp < 0 else 0,
    }
    dominant = min(attractive, key=attractive.get)
    
    print(f"{ri.residue_id}: {ri.total_energy:.2f} kcal/mol "
          f"(dominant: {dominant})")
```

**Typical Patterns:**

| Interaction Type | Dominant Components |
|-----------------|---------------------|
| Salt Bridge | Strong electrostatic |
| Hydrogen Bond | Electrostatic + induction |
| Hydrophobic | Dispersion |
| π-π Stacking | Dispersion + electrostatic |

## Interaction Classification

### Automatic Classification

```python
from kinship.ligand import InteractionClassifier

# Create classifier with custom thresholds
classifier = InteractionClassifier(
    elst_threshold=-2.0,   # Salt bridge threshold
    disp_threshold=-0.5,   # Hydrophobic threshold
    hbond_threshold=-1.5,  # H-bond threshold
    energy_threshold=-0.1, # Minimum interaction energy
    distance_cutoff=5.0,   # Maximum distance
)

# Use with analyzer
analyzer = LigandInteractionAnalyzer(
    apnet_model_dir=models_dir,
    classifier=classifier,
)
```

### Classification Rules

The classifier uses SAPT components to assign types:

1. **Salt Bridge**: Strong electrostatic (< -2 kcal/mol) with charged atoms
2. **Hydrogen Bond**: Significant Elst + Ind with H-bond geometry
3. **Hydrophobic**: Dispersion-dominated C-C interactions
4. **π-π Stacking**: Dispersion between aromatic rings
5. **Cation-π**: Electrostatic + dispersion (cation near aromatic)
6. **VDW**: Other attractive interactions

## Visualization

### PyMOL Export

```python
# Custom export with SAPT-based coloring
def export_ligand_to_pymol(result, output_path, min_energy=-0.5, max_dist=5.0):
    """Export ligand interactions to PyMOL."""
    lines = [
        "# Ligand Interaction Network",
        "# Color by dominant SAPT component:",
        "#   blue = electrostatic dominant",
        "#   orange = dispersion dominant", 
        "#   cyan = mixed strong",
        "",
    ]
    
    for i, ri in enumerate(result.residue_interactions, 1):
        if ri.total_energy > min_energy or ri.distance > max_dist:
            continue
        
        # Determine color from SAPT components
        if abs(ri.elst) > abs(ri.disp) and ri.elst < -0.5:
            color = "blue"
        elif abs(ri.disp) > abs(ri.elst) and ri.disp < -0.3:
            color = "orange"
        elif ri.total_energy < -1.0:
            color = "cyan"
        else:
            color = "gray"
        
        # Get residue number
        res_num = ri.residue_id.split('-')[1]
        
        lines.append(f"distance lig_{i}, resn LIG, resi {res_num}")
        lines.append(f"set dash_color, {color}, lig_{i}")
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
```

### Using with Full Network Export

```python
from kinship.contacts import ContactAnalyzer
from kinship.ligand import LigandInteractionAnalyzer

# Analyze protein-protein contacts
pp_analyzer = ContactAnalyzer(scoring="binary")
pp_result = pp_analyzer.analyze("complex.pdb")

# Analyze protein-ligand contacts
pl_analyzer = LigandInteractionAnalyzer(apnet_model_dir=models_dir)
pl_result = pl_analyzer.analyze_pdb(
    "complex.pdb",
    ligand_resname="LIG",
    binding_site_radius=6.0,
)

# Export combined network (see PTP example for full implementation)
```

## Binding Site Analysis

### Identifying Key Residues

```python
# Sort residues by interaction strength
sorted_residues = sorted(
    result.residue_interactions,
    key=lambda x: x.total_energy
)

print("Top interacting residues:")
for ri in sorted_residues[:10]:
    print(f"  {ri.residue_id}: {ri.total_energy:.2f} kcal/mol")
```

### Energy Decomposition by Residue

```python
import matplotlib.pyplot as plt
import numpy as np

# Get top 10 residues
top_10 = result.get_top_interactions(n=10, by='total_energy')

# Prepare data
labels = [ri.residue_id.split('-')[1] for ri in top_10]
elst = [ri.elst for ri in top_10]
exch = [ri.exch for ri in top_10]
ind = [ri.ind for ri in top_10]
disp = [ri.disp for ri in top_10]

# Stacked bar chart
x = np.arange(len(labels))
width = 0.6

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x, elst, width, label='Electrostatic', color='blue')
ax.bar(x, exch, width, bottom=elst, label='Exchange', color='red')
ax.bar(x, ind, width, bottom=np.array(elst)+np.array(exch), 
       label='Induction', color='green')
ax.bar(x, disp, width, 
       bottom=np.array(elst)+np.array(exch)+np.array(ind),
       label='Dispersion', color='orange')

ax.set_ylabel('Energy (kcal/mol)')
ax.set_xlabel('Residue')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45)
ax.legend()
ax.axhline(0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig('binding_site_energies.png', dpi=150)
plt.show()
```

## Comparing Binding Sites

### Multiple Ligands/Structures

```python
# Analyze multiple complexes
results = {}
for pdb_file in ["complex1.pdb", "complex2.pdb", "complex3.pdb"]:
    result = analyzer.analyze_pdb(
        pdb_file,
        ligand_resname="LIG",
        binding_site_radius=6.0,
    )
    results[Path(pdb_file).stem] = result

# Compare binding site residues
binding_sites = {}
for name, result in results.items():
    residues = set(ri.residue_id.split('-')[1] 
                   for ri in result.residue_interactions
                   if ri.total_energy < -0.5)
    binding_sites[name] = residues

# Find common binding site residues
common = set.intersection(*binding_sites.values())
print(f"Common binding site residues: {common}")
```

## Best Practices

### 1. Structure Preparation

- Include hydrogen atoms (required for accurate predictions)
- Ensure ligand has correct protonation state
- Remove waters unless analyzing water-mediated contacts

### 2. Binding Site Radius

```python
# Start with 6-8 Å for typical drug-like ligands
# Use larger radius for extended ligands
binding_site_radius = 6.0  # Recommended default
```

### 3. Energy Thresholds

```python
# Significant interactions: < -0.5 kcal/mol
# Strong interactions: < -2.0 kcal/mol
# Dominant interactions: < -5.0 kcal/mol
```

## Next Steps

- [Visualization](visualization.md) - Visualize binding sites
- [PTP Example](../examples/ptp-analysis.md) - Complete ligand analysis workflow
- [Shared Network](shared-network.md) - Compare binding sites across homologs
