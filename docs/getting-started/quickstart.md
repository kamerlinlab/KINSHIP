# Quick Start Guide

This guide will walk you through the basic usage of KINSHIP with practical examples.

## Basic Contact Analysis

### Analyzing a Single Structure

```python
from kinship import ContactAnalyzer, InteractionType

# Create analyzer with binary scoring (contact present/absent)
analyzer = ContactAnalyzer(scoring="binary")

# Analyze a PDB file
result = analyzer.analyze("protein.pdb")

# View results
print(f"Total interactions: {result.n_interactions}")
print(f"Scoring type: {result.scoring_type}")

# Get breakdown by type
from collections import Counter
type_counts = Counter(i.interaction_type for i in result.interactions)
for int_type, count in type_counts.most_common():
    print(f"  {int_type.to_string()}: {count}")
```

### Filtering Results

```python
# Filter by interaction type
hbonds = result.filter_by_type([InteractionType.HBOND])
salt_bridges = result.filter_by_type([InteractionType.SALT_BRIDGE])

print(f"Hydrogen bonds: {hbonds.n_interactions}")
print(f"Salt bridges: {salt_bridges.n_interactions}")

# Exclude van der Waals (often noisy)
no_vdw = result.filter_by_type([
    InteractionType.HBOND,
    InteractionType.SALT_BRIDGE,
    InteractionType.HYDROPHOBIC,
    InteractionType.PI_PI,
    InteractionType.CATION_PI,
])
```

### Converting to DataFrame

```python
# Get as pandas DataFrame for easy analysis
df = result.to_dataframe()
print(df.head())

# Save to CSV
df.to_csv("contacts.csv", index=False)
```

## Trajectory Analysis

### Analyzing MD Trajectories

```python
from kinship.contacts import ContactAnalyzer

# Create analyzer with sigmoid scoring (continuous scores)
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze trajectory
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
    stride=10,    # Every 10th frame
)

print(f"Frames analyzed: {result.n_frames}")
print(f"Unique contacts: {result.n_interactions}")
```

### Filtering by Occupancy

```python
# Get contacts present in >50% of frames
high_occupancy = result.filter_by_occupancy(min_occupancy=0.5)
print(f"High occupancy contacts: {high_occupancy.n_interactions}")

# Get occupancy values
for interaction in high_occupancy.interactions[:10]:
    print(f"  {interaction.endpoint1.name}-{interaction.endpoint1.number} -- "
          f"{interaction.endpoint2.name}-{interaction.endpoint2.number}: "
          f"{interaction.occupancy:.2%}")
```

## Visualization

### Exporting to PyMOL

```python
from kinship.visualization import write_dual_pymol

# Interaction dashes and residue spheres, sized by occupancy
paths = write_dual_pymol("all_contacts.pml", interactions=result.interactions)
# visualization/all_contacts_occupancy_interactions.pml
# visualization/all_contacts_occupancy_residues.pml

# In PyMOL:
# load protein.pdb
# @visualization/all_contacts_occupancy_interactions.pml
# @visualization/all_contacts_occupancy_residues.pml
```

`export_interactions_to_pymol(result.interactions, "all_contacts.pml")` writes
the dashes alone to one file. For a trajectory, dash radius follows occupancy
(thicker = more frequent); `min_score=0.3` drops contacts present in fewer
than 30% of frames.

## Saving and Loading Results

### JSON Format (Human-readable)

```python
from kinship.core import serialization

# Save
serialization.save_json(result, "contacts.json")

# Load
loaded = serialization.load_json("contacts.json")
```

### HDF5 Format (Efficient for large data)

```python
# Save trajectory results (compressed)
serialization.save_hdf5(result, "trajectory_contacts.h5")

# Load
loaded = serialization.load_hdf5("trajectory_contacts.h5")
```

## Quick Examples of All Analysis Types

### KIN-style: Shared Network Analysis

```python
from kinship.kin import KINNetwork

# Analyze conservation across homologs (contacts matched by MSA column)
kin = KINNetwork.from_structures(
    ["human.pdb", "mouse.pdb", "yeast.pdb"],
    chain="A",
    contact_analyzer_config={"scoring": "binary"},
)

# Get fully conserved contacts, in human numbering
conserved = kin.find_conserved_interactions(1.0, structure="human")
print(f"Contacts in ALL structures: {len(conserved)}")
```

### KIF-style: Regression Analysis

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import RegressionAnalyzer
from kinship.analysis.collective_variables import extract_rmsd

# Analyze trajectory
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("protein.prmtop", "trajectory.dcd")

# Extract RMSD as target variable
rmsd = extract_rmsd(analyzer.universe, selection="protein and name CA")

# Find correlated contacts
reg = RegressionAnalyzer(result, target_values=rmsd)
top_10 = reg.get_top_interactions(n=10, method="correlation")
```

### KIF-style: Classification Analysis

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

# Analyze two conformational states
analyzer = ContactAnalyzer(scoring="sigmoid")
closed = analyzer.analyze("closed.gro", "closed.xtc")
open_state = analyzer.analyze("open.gro", "open.xtc")

# Find state-discriminating contacts
classifier = ClassificationAnalyzer(
    results={"Closed": closed, "Open": open_state},
    class_names=["Closed", "Open"]
)
js = classifier.calc_js_distances()
top_10 = classifier.get_top_interactions(n=10, method="js_distance")
```

### Network Operations

```python
from kinship.visualization import subtract_networks, intersect_networks

# Find contacts unique to structure A
unique = subtract_networks(result_a, result_b)

# Find contacts common to all structures
common = intersect_networks(result_a, result_b, result_c)
```

## Loading Legacy KIN/KIF Data

If you have existing data from the original KIN or KIF packages, you can load it directly:

```python
from kinship.contacts import load_kif, load_kin_pdb, load_kin_md, load_legacy

# Load KIF contacts (continuous scores from MD)
kif_result = load_kif("kif_contacts.csv")
print(f"Contacts: {kif_result.n_interactions}")
print(f"Frames: {kif_result.n_frames}")

# Load KIN contacts (binary from static structure)
kin_result = load_kin_pdb("KIN_PDB_contacts.txt")

# Auto-detect format
result = load_legacy("contacts.csv")  # Detects KIF vs KIN format
```

### Working with KIF Scores

```python
# Get summary DataFrame
df = kif_result.to_dataframe()
print(df[['contact_id', 'interaction_type', 'occupancy']].head())

# Get per-frame scores for a specific contact
scores = kif_result.get_scores_for_contact(res1_num=3, res2_num=6)
if scores is not None:
    print(f"Mean score: {scores.mean():.3f}")
    print(f"Frames present: {(scores > 0).sum()} / {len(scores)}")

# Search by residue names
scores = kif_result.get_scores_for_contact(
    res1_name='TRP', res1_num=3,
    res2_name='ARG', res2_num=6,
    interaction_type='hbond'
)
```

## Next Steps

Now that you know the basics, explore:

- [Trajectory Analysis](../user-guide/trajectory.md) - In-depth trajectory analysis
- [Shared Network Analysis (KIN)](../user-guide/shared-network.md) - Finding conserved contacts
- [Regression Analysis (KIF)](../user-guide/regression.md) - Correlating contacts with CVs
- [Classification Analysis (KIF)](../user-guide/classification.md) - State discrimination
- [Network Operations](../user-guide/network-operations.md) - Comparing networks
- [Ligand Analysis](../user-guide/ligand.md) - Protein-ligand interactions
- [Visualization](../user-guide/visualization.md) - Advanced visualization options

## Complete Example

Here's a complete workflow combining multiple features:

```python
from pathlib import Path
from kinship import ContactAnalyzer, InteractionType
from kinship.core import serialization
from kinship.visualization import write_dual_pymol

# Setup
pdb_file = Path("protein.pdb")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

# 1. Analyze contacts
analyzer = ContactAnalyzer(
    scoring="binary",
    interaction_types=[
        InteractionType.HBOND,
        InteractionType.SALT_BRIDGE,
        InteractionType.HYDROPHOBIC,
        InteractionType.PI_PI,
        InteractionType.CATION_PI,
    ]  # Exclude VDW
)
result = analyzer.analyze(str(pdb_file))

# 2. Print summary
print(f"Structure: {pdb_file.stem}")
print(f"Total contacts: {result.n_interactions}")

# 3. Save results
serialization.save_json(result, output_dir / "contacts.json")
result.to_dataframe().to_csv(output_dir / "contacts.csv", index=False)

# 4. Export visualization
write_dual_pymol(output_dir / "network.pml", interactions=result.interactions)

print(f"\nResults saved to {output_dir}/")
```

