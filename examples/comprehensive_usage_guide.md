# KINSHIP Comprehensive Usage Guide

This guide demonstrates how to use all current KINSHIP features, including KIN (classification), KIF (regression), WatCon (water networks), and combined analyses.

## Table of Contents

1. [Setup](#setup)
2. [KIN Network: Structure Comparison](#kin-network-structure-comparison)
3. [KIF Network: Trajectory Analysis](#kif-network-trajectory-analysis)
4. [WatCon Network: Water-Mediated Interactions](#watcon-network-water-mediated-interactions)
5. [Combined Analyses](#combined-analyses)
6. [PyMOL Visualization](#pymol-visualization)
7. [Advanced Features](#advanced-features)
8. [Tips and Best Practices](#tips-and-best-practices)

---

## Setup

### Basic Imports

```python
from kinship.kin.kin_network import KINNetwork
from kinship.kif.kif_network import KIFNetwork
from kinship.watcon.watcon_network import WatConNetwork
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.analysis.classification import ClassificationAnalyzer
from kinship.analysis.regression import RegressionAnalyzer
import numpy as np
import pandas as pd
```

### Initialize Contact Analyzer

```python
# Create contact analyzer with custom configuration
contact_config = {
    'distance_cutoff': 4.5,  # Angstroms for hydrogen bonds
    'hbond_angle_cutoff': 30,  # Degrees
    'salt_bridge_distance': 6.0,  # Angstroms
}

analyzer = ContactAnalyzer(**contact_config)
```

---

## KIN Network: Structure Comparison

KIN networks compare interactions across multiple protein structures (e.g., different crystal forms, mutants, or conformers).

### Example 1: Two-Structure Comparison

Compare interaction patterns between two protein structures:

```python
from kinship.kin.kin_network import KINNetwork

# Initialize KIN network
kin = KINNetwork("PTP_Conformers")

# Add first structure (CYM form)
kin.add_structure(
    structure_id="CYM",
    topology="structures/ptp_cym.pdb",
    water_mode='individual'
)

# Add second structure (CSP form)
kin.add_structure(
    structure_id="CSP",
    topology="structures/ptp_csp.pdb",
    water_mode='individual'
)

# Calculate conserved interactions
conserved = kin.find_conserved_interactions(min_conservation=0.5)

print(f"Found {len(conserved)} conserved interactions")
for interaction in conserved:
    print(f"  {interaction.residue1} ↔ {interaction.residue2}: "
          f"{interaction.conservation_score:.2f} conservation")
```

### Example 2: Multi-Structure Family Analysis

Compare interactions across protein family variants:

```python
# Initialize network
kin = KINNetwork("PTP_Family")

# Add multiple structures
structures = [
    ("PTP1B", "structures/ptp1b.pdb"),
    ("PTP1C", "structures/ptp1c.pdb"),
    ("PTP1D", "structures/ptp1d.pdb"),
    ("PTPε", "structures/ptpe.pdb"),
]

for struct_id, pdb_file in structures:
    kin.add_structure(struct_id, topology=pdb_file, water_mode='clustered')

# Find highly conserved interactions (present in most structures)
highly_conserved = kin.find_conserved_interactions(min_conservation=0.8)
print(f"Highly conserved (80%+): {len(highly_conserved)} interactions")

# Analyze conservation with ClassificationAnalyzer
# Group structures into two families
family_labels = {"PTP1B": 0, "PTP1C": 0, "PTP1D": 1, "PTPε": 1}

# Get binary classification results
top_interactions = kin.get_top_interactions(
    n=10,
    group_by_structure=family_labels
)
print("Top discriminating interactions:", top_interactions)
```

### Example 3: Statistics and Analysis

```python
# Get comprehensive statistics
stats = kin.get_class_statistics()
print(stats)

# Export to DataFrame for further analysis
df = kin.to_dataframe()
print(df.head())

# Get top interactions by JS distance (divergence between groups)
js_distances = kin.calc_js_distances()
top_divergent = sorted(js_distances.items(), key=lambda x: x[1], reverse=True)[:5]

for interaction_key, js_dist in top_divergent:
    print(f"{interaction_key}: JS distance = {js_dist:.4f}")

# Get interactions with high mutual information
mutual_info = kin.calc_mutual_information()
top_informative = sorted(mutual_info.items(), key=lambda x: x[1], reverse=True)[:5]

for interaction_key, mi in top_informative:
    print(f"{interaction_key}: Mutual information = {mi:.4f}")
```

---

## KIF Network: Trajectory Analysis

KIF networks analyze interactions in molecular dynamics trajectories, identifying which interactions correlate with conformational changes.

### Example 1: Basic Trajectory Analysis

Analyze a single trajectory with continuous target variable (RMSD):

```python
from kinship.kif.kif_network import KIFNetwork

# Initialize KIF network
kif = KIFNetwork("PTP_MD")

# Add trajectory
trajectory_data = {
    'topology': 'traj/ptp_md.prmtop',
    'trajectory': 'traj/ptp_md.dcd',
    'target_values': np.array([0.0, 1.5, 2.3, 2.8, 3.1, 2.9, 2.5, 1.8, 1.2, 0.5]),
    'target_name': 'RMSD (Å)',
    'target_type': 'continuous'
}

kif.add_trajectory(**trajectory_data)

# Calculate importance scores
importance_scores = kif.calculate_importance_scores(method='mutual_info')

# Get top interactions by importance
top_important = sorted(importance_scores.items(), 
                       key=lambda x: x[1], reverse=True)[:10]

print("Top 10 Important Interactions:")
for interaction_key, score in top_important:
    print(f"  {interaction_key}: {score:.4f}")

# Get interactions with high linear correlation
correlations = kif.calc_linear_correlation()
top_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

print("\nTop 10 Correlated Interactions:")
for interaction_key, corr in top_corr:
    print(f"  {interaction_key}: correlation = {corr:.4f}")
```

### Example 2: Multi-Trajectory Comparison

Compare importance across different simulation conditions:

```python
# Initialize KIF network
kif = KIFNetwork("PTP_Comparison")

# Trajectory 1: Wild-type at 300K
trajectory1 = {
    'topology': 'traj/wt_300k.prmtop',
    'trajectory': 'traj/wt_300k.dcd',
    'target_values': rmsd_wt_300k,
    'target_name': 'WT_300K_RMSD',
    'target_type': 'continuous'
}

# Trajectory 2: Mutant at 300K
trajectory2 = {
    'topology': 'traj/mut_300k.prmtop',
    'trajectory': 'traj/mut_300k.dcd',
    'target_values': rmsd_mut_300k,
    'target_name': 'MUT_300K_RMSD',
    'target_type': 'continuous'
}

# Add both trajectories
kif.add_trajectory(**trajectory1)
scores1 = kif.calculate_importance_scores(method='correlation')

kif.add_trajectory(**trajectory2)
scores2 = kif.calculate_importance_scores(method='correlation')

# Compare scores
comparison = pd.DataFrame({
    'WT_300K': scores1,
    'MUT_300K': scores2
})
comparison['Difference'] = abs(comparison['WT_300K'] - comparison['MUT_300K'])
comparison = comparison.sort_values('Difference', ascending=False)

print("Top interactions with different importance between WT and mutant:")
print(comparison.head(10))
```

### Example 3: Classification Target (Discrete States)

Analyze transitions between discrete conformational states:

```python
# Create categorical target (e.g., "closed" vs "open" state)
# 0 = closed, 1 = open
state_labels = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])

trajectory_data = {
    'topology': 'traj/ptp_states.prmtop',
    'trajectory': 'traj/ptp_states.dcd',
    'target_values': state_labels,
    'target_name': 'Conformational_State',
    'target_type': 'categorical'  # Use classifier instead of regressor
}

kif.add_trajectory(**trajectory_data)

# Calculate mutual information (better for categorical data)
mutual_info = kif.calc_mutual_information()

# Get interactions that discriminate between states
state_discriminators = sorted(mutual_info.items(), 
                              key=lambda x: x[1], reverse=True)[:15]

print("Interactions discriminating open vs closed states:")
for interaction_key, mi in state_discriminators:
    print(f"  {interaction_key}: MI = {mi:.4f}")
```

---

## WatCon Network: Water-Mediated Interactions

WatCon networks analyze water-mediated interactions, including conservation across structures and importance for conformational changes.

### Example 1: Water Conservation Across Structures

Identify water-mediated interactions conserved across multiple structures:

```python
from kinship.watcon.watcon_network import WatConNetwork

# Initialize WatCon network
watcon = WatConNetwork("PTP_Waters")

# Add structures with water clustering
watcon.add_structure(
    "PTP_A",
    topology="structures/ptp_a.pdb",
    water_mode='clustered',
    water_clustering_method='auto'  # Auto-detect based on structure
)

watcon.add_structure(
    "PTP_B",
    topology="structures/ptp_b.pdb",
    water_mode='clustered',
    water_clustering_method='auto'
)

watcon.add_structure(
    "PTP_C",
    topology="structures/ptp_c.pdb",
    water_mode='clustered',
    water_clustering_method='auto'
)

# Find conserved water interactions
conserved_waters = watcon.find_conserved_water_interactions(min_conservation=0.5)

print(f"Found {len(conserved_waters)} conserved water-mediated interactions")
print("\nTop conserved water interactions:")
for i, interaction in enumerate(conserved_waters[:5], 1):
    conservation = interaction.metadata.get('conservation_score', 0)
    print(f"  {i}. {interaction.residue1} ↔ {interaction.residue2}")
    print(f"     Type: {interaction.interaction_type}, Conservation: {conservation:.2f}")
    print(f"     Distance: {interaction.distance:.2f} Å\n")
```

### Example 2: Water Importance in Dynamics

Identify water molecules important for conformational changes:

```python
# Initialize WatCon network
watcon = WatConNetwork("PTP_WaterDynamics")

# Add trajectory with water molecules
watcon.add_trajectory(
    topology="traj/ptp_water.prmtop",
    trajectory="traj/ptp_water.dcd",
    target_values=rmsd_values,  # RMSD or other metric
    target_type='continuous',
    water_mode='individual',
    water_clustering_method='density'
)

# Calculate water importance scores
importance = watcon.calculate_water_importance_scores(method='mutual_info')

print("Top 15 important water molecules:")
for i, (water_id, score) in enumerate(sorted(importance.items(), 
                                             key=lambda x: x[1], reverse=True)[:15], 1):
    print(f"  {i}. Water {water_id}: importance = {score:.4f}")

# Get quantitative analysis
stats = watcon.analyze()
print(f"\nWater network statistics:")
print(f"  Total water interactions: {len(stats.get('interactions', []))}")
print(f"  Conserved interactions: {stats.get('conserved_water_interactions', 0)}")
print(f"  Important water molecules: {stats.get('water_importance_scores', 0)}")
```

### Example 3: Combined Conservation and Importance

Identify water interactions that are both conserved AND important:

```python
# Find conserved interactions from structures
conserved_waters = watcon.find_conserved_water_interactions(min_conservation=0.7)

# Calculate importance from trajectory
importance = watcon.calculate_water_importance_scores(method='correlation')

# Find overlapping interactions
conserved_and_important = []
for interaction in conserved_waters:
    # Extract water ID from interaction
    water_res = interaction.residue2 if 'HOH' in interaction.residue2 else interaction.residue1
    water_id = water_res.split('-')[1]  # Extract residue number
    
    if water_id in importance and importance[water_id] > 0.5:
        conserved_and_important.append({
            'interaction': interaction,
            'conservation': interaction.metadata.get('conservation_score', 0),
            'importance': importance[water_id]
        })

# Sort by combined score
conserved_and_important.sort(
    key=lambda x: (x['conservation'] + x['importance']) / 2, 
    reverse=True
)

print("Interactions that are both conserved AND important:")
for item in conserved_and_important[:10]:
    inter = item['interaction']
    print(f"  {inter.residue1} ↔ {inter.residue2}")
    print(f"    Conservation: {item['conservation']:.2f}, Importance: {item['importance']:.2f}")
```

---

## Combined Analyses

Integrate multiple network types to get comprehensive understanding of protein interactions.

### Example 1: Structure Comparison + Water Analysis

Compare water networks between two structures:

```python
# First: Run KIN analysis on protein-protein interactions
kin = KINNetwork("PTP_Structures")
kin.add_structure("Form_A", topology="ptp_a.pdb", water_mode='individual')
kin.add_structure("Form_B", topology="ptp_b.pdb", water_mode='individual')

protein_conserved = kin.find_conserved_interactions(min_conservation=0.5)

# Second: Run WatCon analysis on same structures with water
watcon = WatConNetwork("PTP_Waters")
watcon.add_structure("Form_A", topology="ptp_a.pdb", water_mode='clustered')
watcon.add_structure("Form_B", topology="ptp_b.pdb", water_mode='clustered')

water_conserved = watcon.find_conserved_water_interactions(min_conservation=0.5)

# Compare results
print(f"Protein-protein conserved: {len(protein_conserved)}")
print(f"Water-mediated conserved: {len(water_conserved)}")

# Find protein residues involved in water-mediated interactions
water_residues = set()
for interaction in water_conserved:
    if 'HOH' not in interaction.residue1:
        water_residues.add(interaction.residue1)
    if 'HOH' not in interaction.residue2:
        water_residues.add(interaction.residue2)

# Check overlap with protein-protein interactions
protein_residues = set()
for interaction in protein_conserved:
    protein_residues.add(interaction.residue1)
    protein_residues.add(interaction.residue2)

overlap = water_residues & protein_residues

print(f"\nProtein residues in water-mediated interactions: {len(water_residues)}")
print(f"Protein residues in direct protein interactions: {len(protein_residues)}")
print(f"Residues involved in both: {len(overlap)}")
```

### Example 2: Static Structure + Trajectory Analysis

Combine snapshot analysis with dynamics:

```python
# Static analysis: Find conserved structures in ensemble of PDB files
kin = KINNetwork("PTP_Ensemble")
pdb_files = [
    ("snap_1", "snapshots/frame_1.pdb"),
    ("snap_2", "snapshots/frame_2.pdb"),
    ("snap_3", "snapshots/frame_3.pdb"),
]

for struct_id, pdb in pdb_files:
    kin.add_structure(struct_id, topology=pdb)

snapshot_conserved = kin.find_conserved_interactions(min_conservation=0.7)
print(f"Interactions conserved in {len(snapshot_conserved)} snapshots")

# Dynamic analysis: Analyze full trajectory
kif = KIFNetwork("PTP_Dynamics")
kif.add_trajectory(
    topology="traj/ptp.prmtop",
    trajectory="traj/ptp.dcd",
    target_values=rmsd_values
)

trajectory_important = kif.calculate_importance_scores()

# Compare: Which conserved snapshot interactions are important?
trajectory_dict = dict(trajectory_important)

print("\nConserved snapshot interactions ranked by trajectory importance:")
snapshot_dict = {str(inter.to_key()): inter for inter in snapshot_conserved}

for key, interaction in sorted(snapshot_dict.items(), 
                               key=lambda x: trajectory_dict.get(x[0], 0), 
                               reverse=True)[:10]:
    importance = trajectory_dict.get(key, 0)
    print(f"  {key}: trajectory importance = {importance:.4f}")
```

### Example 3: Multi-Target Analysis

Analyze same trajectory against multiple different targets:

```python
# Initialize trajectory once
kif = KIFNetwork("PTP_MultiTarget")

trajectory_file = "traj/ptp_md.dcd"
topology_file = "traj/ptp_md.prmtop"

# Target 1: RMSD from initial
rmsd_trajectory = np.array([0.0, 1.5, 2.3, 3.1, 3.5, 3.2, 2.8, 1.9, 0.8])
kif.add_trajectory(
    topology=topology_file,
    trajectory=trajectory_file,
    target_values=rmsd_trajectory,
    target_name='RMSD'
)
scores_rmsd = kif.calculate_importance_scores(method='correlation')

# Target 2: Distance between two specific residues
inter_residue_dist = np.array([5.2, 5.5, 6.1, 7.2, 7.9, 7.5, 6.8, 5.9, 5.1])
kif.add_trajectory(
    topology=topology_file,
    trajectory=trajectory_file,
    target_values=inter_residue_dist,
    target_name='Res_Distance'
)
scores_dist = kif.calculate_importance_scores(method='correlation')

# Target 3: Radius of gyration
rg_values = np.array([24.1, 24.3, 24.8, 25.2, 25.5, 25.1, 24.7, 24.3, 24.0])
kif.add_trajectory(
    topology=topology_file,
    trajectory=trajectory_file,
    target_values=rg_values,
    target_name='Rg'
)
scores_rg = kif.calculate_importance_scores(method='correlation')

# Compare across all targets
comparison_df = pd.DataFrame({
    'RMSD': scores_rmsd,
    'Res_Distance': scores_dist,
    'Rg': scores_rg,
})

# Interactions important for all targets
universal_important = comparison_df[(comparison_df > 0.5).all(axis=1)]
print(f"Interactions important for all metrics: {len(universal_important)}")
print(universal_important.head())
```

---

## PyMOL Visualization

Export your networks to PyMOL for 3D visualization.

### Example 1: Conserved Interactions

Visualize conserved protein-protein interactions:

```python
# Analyze structures
kin = KINNetwork("PTP")
kin.add_structure("Form_A", "ptp_a.pdb")
kin.add_structure("Form_B", "ptp_b.pdb")

conserved = kin.find_conserved_interactions(min_conservation=0.5)

# Generate PyMOL script
kin.visualize(
    output_path="ptp_conserved.pml",
    format="pymol",
    min_frequency=0.5,
    color_by_type=True
)

print("PyMOL script saved to ptp_conserved.pml")
print("Load PDB file in PyMOL, then run: @ptp_conserved.pml")
```

### Example 2: Water Network with Conservation Coloring

Visualize water interactions with conservation-based coloring:

```python
# Analyze water networks
watcon = WatConNetwork("PTP_Waters")
watcon.add_structure("Form_A", "ptp_a.pdb", water_mode='clustered')
watcon.add_structure("Form_B", "ptp_b.pdb", water_mode='clustered')

# Generate visualization with conservation coloring
watcon.visualize(
    output_path="ptp_water_conservation.pml",
    format="pymol",
    min_conservation=0.5,
    color_by_conservation=True,
    weighted=True,
    min_radius=0.05,
    max_radius=0.3
)

# Explanation:
# - Red edges = rare water interactions (low conservation)
# - Green edges = highly conserved water interactions
# - Edge thickness = degree of conservation
# - Water-water distances use O atom
# - Protein-water distances use CA for protein, O for water
```

### Example 3: Trajectory Importance Coloring

Visualize importance of interactions in dynamics:

```python
# Analyze trajectory
kif = KIFNetwork("PTP_Dynamics")
kif.add_trajectory(
    topology="traj/ptp.prmtop",
    trajectory="traj/ptp.dcd",
    target_values=rmsd_values
)

# Generate visualization with importance coloring
kif.visualize(
    output_path="ptp_importance.pml",
    format="pymol",
    min_importance=0.3,
    color_by_importance=True,
    weighted=True
)

# Explanation:
# - Blue edges = low importance (weak correlation with RMSD)
# - Yellow edges = high importance (strong correlation with RMSD)
# - Edge thickness = strength of importance score
```

### Example 4: Water Importance from Trajectory

```python
# Analyze water trajectories
watcon = WatConNetwork("PTP_WaterDynamics")
watcon.add_trajectory(
    topology="traj/ptp_water.prmtop",
    trajectory="traj/ptp_water.dcd",
    target_values=rmsd_values,
    water_mode='individual'
)

# Visualize which waters are important for motion
watcon.visualize(
    output_path="ptp_water_importance.pml",
    format="pymol",
    color_by_importance=True,
    min_importance=0.5,
    weighted=True
)
```

---

## Advanced Features

### Feature 1: Custom Scoring Methods

Get different perspectives on the same data:

```python
# KIN analysis with both scoring methods
kin = KINNetwork("PTP")
kin.add_structure("A", "a.pdb")
kin.add_structure("B", "b.pdb")

# Method 1: Jensen-Shannon distance (measures divergence)
js_distances = kin.calc_js_distances()
print("Jensen-Shannon distances (structural divergence):")
print(sorted(js_distances.items(), key=lambda x: x[1], reverse=True)[:5])

# Method 2: Mutual information (statistical association)
mi_scores = kin.calc_mutual_information()
print("\nMutual information (statistical association):")
print(sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)[:5])

# They measure different things!
# JS distance: How different are the interaction patterns?
# MI: How much do changes in one interaction predict changes in others?
```

### Feature 2: Exporting Data for External Analysis

```python
# Convert to DataFrame for pandas analysis
kin = KINNetwork("PTP")
kin.add_structure("A", "a.pdb")
kin.add_structure("B", "b.pdb")

df = kin.to_dataframe()
print(df.columns)
# ['residue1', 'residue2', 'interaction_type', 'frequency', ...]

# Export to CSV
kin.to_csv("kin_results.csv")

# Further analysis
df = pd.read_csv("kin_results.csv")
by_type = df.groupby('interaction_type')['frequency'].mean()
print("Average frequency by interaction type:")
print(by_type)
```

### Feature 3: Custom Interaction Filtering

```python
# Get interactions matching specific criteria
interactions = kin.get_interactions(min_frequency=0.7)

# Filter protein residues (exclude water)
protein_interactions = [
    i for i in interactions 
    if 'HOH' not in i.residue1 and 'HOH' not in i.residue2
]

# Filter by residue range
active_site_interactions = [
    i for i in interactions
    if any(50 <= int(r.split('-')[1]) <= 150 for r in [i.residue1, i.residue2])
]

print(f"Total: {len(interactions)}")
print(f"Protein-protein: {len(protein_interactions)}")
print(f"Active site region: {len(active_site_interactions)}")
```

### Feature 4: Visualizing Top Interactions

```python
# Get top interactions by different metrics
top_n = 10

top_by_frequency = kin.get_top_interactions(n=top_n, method='frequency')
top_by_js_distance = kin.get_top_interactions(n=top_n, method='js_distance')
top_by_mutual_info = kin.get_top_interactions(n=top_n, method='mutual_info')

# Create comparison visualization
results = pd.DataFrame({
    'Top by Frequency': [str(i.to_key()) for i in top_by_frequency[:5]],
    'Top by JS Distance': [str(i.to_key()) for i in top_by_js_distance[:5]],
    'Top by Mutual Info': [str(i.to_key()) for i in top_by_mutual_info[:5]],
})

print(results)
```

---

## Tips and Best Practices

### Tip 1: Choosing Between KIN and KIF

| Scenario | Use KIN | Use KIF |
|----------|---------|---------|
| Comparing static structures | ✓ | ✗ |
| Analyzing single trajectory | ✗ | ✓ |
| Multiple snapshots from MD | ✓ | ✓ |
| Ensemble of PDB files | ✓ | ✗ |
| Correlating with property | ✗ | ✓ |
| Classification into groups | ✓ | ✓ |

### Tip 2: Water Mode Selection

```python
# Use 'individual' for:
# - Static structures where exact water position is meaningful
# - Small number of structures
# - Detailed water-specific analysis

network.add_structure(..., water_mode='individual')

# Use 'clustered' for:
# - Multiple structures (water positions vary)
# - Identifying conserved water binding sites
# - Building virtual water "residues"

network.add_structure(..., water_mode='clustered')
```

### Tip 3: Clustering Method Selection

```python
# Auto-detect (recommended):
watcon.add_structure(..., water_clustering_method='auto')
# → Uses density-based for trajectories, HDBSCAN for static

# Manual selection:
# density: Best for trajectories, identifies persistent positions
# hdbscan: Best for static structures, robust to outliers
# dbscan: Good for simple cases, requires epsilon tuning
# optics: Like DBSCAN but doesn't require epsilon

watcon.add_structure(..., water_clustering_method='hdbscan')
```

### Tip 4: Threshold Selection

```python
# Conservation threshold (KIN/WatCon):
# 0.5 = interaction present in 50%+ of structures (lenient)
# 0.7 = interaction present in 70%+ of structures (moderate)
# 0.9 = interaction present in 90%+ of structures (strict)

conserved = network.find_conserved_interactions(min_conservation=0.7)

# Importance threshold (KIF):
# 0.3 = weak correlation/association
# 0.5 = moderate importance
# 0.7 = strong importance
# 0.9 = very strong importance

important = network.calculate_importance_scores()
filtered = {k: v for k, v in important.items() if v > 0.5}
```

### Tip 5: Performance Optimization

```python
# For large trajectories, use fast mode:
kif.add_trajectory(..., fast=True, include_waters=False)

# For water analysis, use appropriate sampling:
# - Too many frames: slow, redundant
# - Too few frames: poor statistics

# Typical: sample every 10-100 frames depending on trajectory length

# For multi-structure analysis:
# - Use water_mode='clustered' to reduce computational cost
# - Skip water analysis if not interested: water_mode='individual'

# Parallelization: KINSHIP uses numpy/pandas internally
# which often auto-parallelizes; consider using:
# - OMP_NUM_THREADS environment variable
# - MKL_NUM_THREADS for Intel MKL backend
```

### Tip 6: Interpreting Results

```python
# High conservation + High importance = 
#   "Core interaction, conserved and dynamic"

# High conservation + Low importance =
#   "Structural scaffold, stable across conditions"

# Low conservation + High importance =
#   "Conditional interaction, important for dynamics"

# Low conservation + Low importance =
#   "Peripheral, may be noise or transient"

# Use this framework to prioritize interactions
```

### Tip 7: Quality Control

```python
# Always check your data:
print(f"Analyzed {len(kin.interactions)} interactions")
print(f"Structures: {len(kin.structures)}")
print(f"Average frequency: {np.mean([i.frequency for i in kin.interactions]):.2f}")

# Check for artifacts:
conserved = kin.find_conserved_interactions()
print(f"Conserved interactions: {len(conserved)}")
print(f"Max conservation: {max(i.frequency for i in conserved) if conserved else 0}")

# Validate visualization output:
print("PyMOL script size:", os.path.getsize("output.pml"), "bytes")

# Ensure all files loaded correctly
for struct_id, result in kin.contact_results.items():
    print(f"{struct_id}: {len(result.interactions)} interactions")
```

---

## Example: Complete Workflow

Here's a complete example combining everything:

```python
import numpy as np
from kinship.kin.kin_network import KINNetwork
from kinship.kif.kif_network import KIFNetwork
from kinship.watcon.watcon_network import WatConNetwork

# ============================================
# STEP 1: Compare structures (KIN)
# ============================================

kin = KINNetwork("PTP_Analysis")

# Add structures
for struct_id in ["Form_A", "Form_B", "Form_C"]:
    pdb_file = f"structures/{struct_id}.pdb"
    kin.add_structure(struct_id, topology=pdb_file, water_mode='individual')

# Find conserved interactions
conserved_protein = kin.find_conserved_interactions(min_conservation=0.6)
print(f"Step 1: Found {len(conserved_protein)} conserved protein interactions")

# ============================================
# STEP 2: Analyze trajectory (KIF)
# ============================================

kif = KIFNetwork("PTP_Dynamics")

rmsd_values = np.loadtxt("analysis/rmsd.txt")
kif.add_trajectory(
    topology="traj/ptp.prmtop",
    trajectory="traj/ptp.dcd",
    target_values=rmsd_values
)

importance = kif.calculate_importance_scores(method='mutual_info')
top_important = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
print(f"Step 2: Top 5 important interactions:")
for inter, score in top_important:
    print(f"  {inter}: {score:.4f}")

# ============================================
# STEP 3: Analyze water networks (WatCon)
# ============================================

watcon = WatConNetwork("PTP_Waters")

# Structure-based water conservation
watcon.add_structure("Form_A", "structures/Form_A.pdb", water_mode='clustered')
watcon.add_structure("Form_B", "structures/Form_B.pdb", water_mode='clustered')

conserved_waters = watcon.find_conserved_water_interactions(min_conservation=0.5)
print(f"Step 3: Found {len(conserved_waters)} conserved water interactions")

# Trajectory-based water importance
watcon.add_trajectory(
    topology="traj/ptp_water.prmtop",
    trajectory="traj/ptp_water.dcd",
    target_values=rmsd_values,
    water_mode='individual'
)

water_importance = watcon.calculate_water_importance_scores()
print(f"Step 3b: Identified {len(water_importance)} important waters")

# ============================================
# STEP 4: Visualize results
# ============================================

# Protein interactions
kin.visualize("results/kin_conserved.pml", color_by_type=True, min_frequency=0.6)

# Important interactions from dynamics
kif.visualize("results/kif_important.pml", color_by_importance=True)

# Water network with conservation coloring
watcon.visualize(
    "results/watcon_conserved_waters.pml",
    color_by_conservation=True,
    min_conservation=0.5
)

# Water network with importance coloring
watcon.visualize(
    "results/watcon_important_waters.pml",
    color_by_importance=True
)

print("\nStep 4: Visualizations saved!")
print("  - results/kin_conserved.pml")
print("  - results/kif_important.pml")
print("  - results/watcon_conserved_waters.pml")
print("  - results/watcon_important_waters.pml")

# ============================================
# STEP 5: Export for further analysis
# ============================================

kin.to_csv("results/kin_results.csv")
kif.to_csv("results/kif_results.csv")

print("\nStep 5: Results exported to CSV")
print("Use Excel/Python/R for further analysis")
```

---

## Troubleshooting

**Q: No interactions found**
- Check that PDB files are in correct format
- Verify distance_cutoff is reasonable (4.5 Å for H-bonds)
- Ensure structures have protein residues in expected range

**Q: Memory error with large trajectory**
- Reduce trajectory by sampling fewer frames
- Use `fast=True` mode for initial analysis
- Process trajectory in chunks if supported

**Q: Visualization script doesn't work in PyMOL**
- Ensure PDB file is loaded BEFORE running script
- Check that script path is relative to PyMOL working directory
- Verify residue numbers match between PDB and script

**Q: Low conservation scores**
- Check that structures are properly aligned
- Try lower `min_conservation` threshold
- Verify structures are actually similar

**Q: Low importance scores in trajectory**
- Ensure target variable has sufficient variation
- Check that trajectory is long enough for statistics
- Try different scoring method (correlation vs mutual_info)

---

## References and Further Reading

- KINSHIP Documentation: See `docs/` directory
- Contact Analyzer: See `kinship/contacts/contact_analyzer.py`
- Network Classes: See `kinship/kin/`, `kinship/kif/`, `kinship/watcon/`
- Analysis Methods: See `kinship/analysis/`
- Visualization: See `kinship/visualization/pymol_export.py`

Happy analyzing! 🧬
