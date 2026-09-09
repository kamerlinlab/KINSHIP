# Contact Analysis

The `ContactAnalyzer` is the main entry point for detecting molecular interactions in protein structures.

## Overview

KINSHIP detects 6 types of non-covalent interactions:

| Interaction Type | Description | Typical Distance |
|-----------------|-------------|------------------|
| **Salt Bridge** | Electrostatic between charged groups | < 4.0 Å |
| **Hydrogen Bond** | D-H···A interactions | < 3.5 Å |
| **Hydrophobic** | Between non-polar residues | < 4.5 Å |
| **π-π Stacking** | Aromatic ring interactions | < 5.5 Å |
| **Cation-π** | Cation to aromatic ring | < 6.0 Å |
| **Van der Waals** | General close contacts | < 4.0 Å |

## Creating an Analyzer

### Binary Scoring (KIN-style)

Binary scoring assigns 1.0 if a contact exists, 0.0 otherwise:

```python
from kinship.contacts import ContactAnalyzer

# Default: binary scoring
analyzer = ContactAnalyzer(scoring="binary")
```

### Sigmoid Scoring (KIF-style)

Sigmoid scoring provides a continuous score based on distance:

```python
# Sigmoid scoring with default parameters
analyzer = ContactAnalyzer(scoring="sigmoid")

# Custom sigmoid parameters
analyzer = ContactAnalyzer(
    scoring="sigmoid",
    midpoint=4.0,      # Distance at which score = 0.5
    steepness=5.0,     # How quickly score drops with distance
)
```

The sigmoid function is:

$$
score = \frac{1}{1 + e^{k(d - d_0)}}
$$

Where:

- $d$ is the measured distance
- $d_0$ is the midpoint
- $k$ is the steepness

### Selecting Interaction Types

```python
from kinship.contacts import ContactAnalyzer, InteractionType

# Analyze only specific types
analyzer = ContactAnalyzer(
    scoring="binary",
    interaction_types=[
        InteractionType.HBOND,
        InteractionType.SALT_BRIDGE,
        InteractionType.HYDROPHOBIC,
    ]
)

# Exclude VDW (often noisy)
all_but_vdw = [t for t in InteractionType if t != InteractionType.VDW]
analyzer = ContactAnalyzer(interaction_types=all_but_vdw)
```

## Analyzing Structures

### Single PDB File

```python
result = analyzer.analyze("protein.pdb")

print(f"Interactions found: {result.n_interactions}")
print(f"Scoring type: {result.scoring_type}")
```

### With Chain Selection

```python
# Analyze only chain A
result = analyzer.analyze("protein.pdb", selection="chainID A")

# Analyze interface between chains
result = analyzer.analyze(
    "complex.pdb",
    selection="chainID A or chainID B"
)
```

### Fast Mode

For quick screening, skip expensive calculations:

```python
# Fast mode: uses simplified detection
result = analyzer.analyze("protein.pdb", fast=True)

# Full mode: complete H-bond and geometric analysis
result = analyzer.analyze("protein.pdb", fast=False)
```

## Working with Results

### ContactResult Object

The `ContactResult` object contains all detected interactions:

```python
result = analyzer.analyze("protein.pdb")

# Basic properties
print(result.n_interactions)   # Number of interactions
print(result.scoring_type)     # "binary" or "sigmoid"
print(result.source_file)      # Input file path

# Access individual interactions
for interaction in result.interactions[:5]:
    print(f"{interaction.endpoint1.name}-{interaction.endpoint1.number} -- "
          f"{interaction.endpoint2.name}-{interaction.endpoint2.number}: "
          f"{interaction.interaction_type.to_string()}")
```

### Filtering

```python
# By interaction type
hbonds = result.filter_by_type([InteractionType.HBOND])

# By score/occupancy (for trajectory results)
high_occ = result.filter_by_occupancy(min_occupancy=0.5)

# By residue
res50_contacts = [i for i in result.interactions 
                  if i.endpoint1.number == 50 or i.endpoint2.number == 50]
```

### Converting to DataFrame

```python
df = result.to_dataframe()

# DataFrame columns:
# - res1_name, res1_num, res1_chain
# - res2_name, res2_num, res2_chain  
# - interaction_type
# - distance
# - score/occupancy

# Filter in pandas
strong_contacts = df[df['score'] > 0.8]
```

## Interaction Types in Detail

### Salt Bridges

Detected between oppositely charged groups:

- **Positive**: ARG (guanidinium), LYS (amine), HIS (imidazole)
- **Negative**: ASP, GLU (carboxylate)

```python
salt_bridges = result.filter_by_type([InteractionType.SALT_BRIDGE])
```

### Hydrogen Bonds

Requires:

- Donor: N-H or O-H
- Acceptor: N or O
- D-H···A distance < 3.5 Å
- D-H···A angle > 120°

!!! note "Hydrogen Atoms Required"
    H-bond detection requires explicit hydrogen atoms. Add them with:
    
    ```bash
    reduce protein.pdb > protein_H.pdb
    ```

### Hydrophobic Interactions

Between non-polar residues:

- ALA, VAL, ILE, LEU, MET, PHE, TRP, PRO, TYR

Carbon-carbon distances < 4.5 Å.

### π-π Stacking

Between aromatic rings (PHE, TYR, TRP, HIS):

- Ring centroid distance < 5.5 Å
- Proper geometric orientation

### Cation-π

Between cations (LYS, ARG) and aromatic rings:

- Cation to ring centroid < 6.0 Å

## Best Practices

### 1. Structure Preparation

```python
# Ensure hydrogens are present for H-bond detection
# Use reduce or PyMOL h_add

# Check for missing atoms
import MDAnalysis as mda
u = mda.Universe("protein.pdb")
print(f"Total atoms: {len(u.atoms)}")
```

### 2. Excluding Noisy Contacts

```python
# VDW contacts are often too numerous
analyzer = ContactAnalyzer(
    interaction_types=[
        InteractionType.SALT_BRIDGE,
        InteractionType.HBOND,
        InteractionType.HYDROPHOBIC,
        InteractionType.PI_PI,
        InteractionType.CATION_PI,
    ]
)
```

### 3. Sequential Neighbors

By default, contacts between residues i and i±1 are excluded (backbone contacts). To include them:

```python
result = analyzer.analyze("protein.pdb", exclude_neighbors=False)
```

## Next Steps

- [Trajectory Analysis](trajectory.md) - Analyze MD simulations
- [Regression Analysis](regression.md) - Correlate contacts with CVs
- [Visualization](visualization.md) - Generate PyMOL scripts
