# Regression Analysis (KIF-style)

Identify interactions that correlate with conformational changes using statistical methods.

## Overview

The regression analysis module implements the KIF (Key Interactions Finder) approach:

1. **Contact Analysis**: Detect contacts across trajectory frames
2. **CV Extraction**: Extract collective variables (RMSD, distances, etc.)
3. **Statistical Correlation**: Find contacts correlated with CV changes
4. **Ranking**: Identify key interactions driving conformational changes

## Basic Workflow

### Complete Example

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import RegressionAnalyzer
from kinship.analysis.collective_variables import extract_rmsd

# Step 1: Analyze trajectory contacts
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
)

# Step 2: Extract collective variable
rmsd = extract_rmsd(
    analyzer.universe,
    selection="protein and name CA",
)

# Step 3: Create regression analyzer
reg = RegressionAnalyzer(result, target_values=rmsd)

# Step 4: Calculate correlations
correlations = reg.calc_linear_correlation()

# Step 5: Get top interactions
top_10 = reg.get_top_interactions(n=10, method="correlation")
print("\nTop 10 interactions correlated with RMSD:")
for name, score in top_10:
    print(f"  {name}: r = {score:+.4f}")
```

## Collective Variables

### Built-in CV Extractors

KINSHIP provides several CV extractors:

```python
from kinship.analysis.collective_variables import (
    extract_rmsd,
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
)
```

### RMSD

Root Mean Square Deviation from reference structure:

```python
# RMSD of CA atoms
rmsd = extract_rmsd(
    universe,
    selection="protein and name CA",
    reference=None,  # Use first frame as reference
)

# RMSD to external reference
ref_universe = mda.Universe("reference.pdb")
rmsd = extract_rmsd(
    universe,
    selection="protein and name CA",
    reference=ref_universe,
)
```

### Distance

Distance between two atom selections:

```python
# Distance between domain centers
dist = extract_distance(
    universe,
    selection1="resid 1-50 and name CA",
    selection2="resid 100-150 and name CA",
)

# Distance between specific atoms
dist = extract_distance(
    universe,
    selection1="resid 50 and name CA",
    selection2="resid 150 and name CA",
)
```

### Angle

Angle between three points:

```python
angle = extract_angle(
    universe,
    selection1="resid 10 and name CA",  # Point A
    selection2="resid 50 and name CA",  # Vertex
    selection3="resid 90 and name CA",  # Point B
)
```

### Dihedral Angle

```python
# Backbone phi angle for residue 50
phi = extract_dihedral(
    universe,
    selection1="resid 49 and name C",
    selection2="resid 50 and name N",
    selection3="resid 50 and name CA",
    selection4="resid 50 and name C",
)
```

### Radius of Gyration

Measure of protein compactness:

```python
rog = extract_radius_of_gyration(
    universe,
    selection="protein",
)
```

### Custom CV

Define your own CV function:

```python
def z_position(universe):
    """Z coordinate of protein center of mass."""
    return universe.select_atoms("protein").center_of_mass()[2]

z_com = extract_custom(universe, z_position)
```

### CV Normalization

```python
from kinship.analysis.collective_variables import normalize_cv

# Min-max scaling to [0, 1]
normalized = normalize_cv(rmsd, method="minmax")

# Z-score normalization
standardized = normalize_cv(rmsd, method="zscore")
```

## Statistical Methods

### Linear Correlation (Pearson)

Measures linear relationship between contact score and CV:

```python
correlations = reg.calc_linear_correlation()

# Get specific contact's correlation
contact_name = "SER-50-A_GLU-100-A_hbond"
r = correlations.get(contact_name, 0)
print(f"Pearson r = {r:.4f}")
```

**Interpretation:**

- $r > 0$: Contact increases as CV increases
- $r < 0$: Contact decreases as CV increases
- $|r| > 0.7$: Strong correlation
- $|r| > 0.4$: Moderate correlation

### Mutual Information

Captures non-linear relationships:

```python
mi = reg.calc_mutual_information()

# MI values are always positive
# Higher = stronger relationship (linear or non-linear)
```

**When to use MI:**

- Non-linear relationships expected
- Complex conformational changes
- When Pearson correlation may miss patterns

### Combined Ranking

```python
# Rank by absolute correlation
by_corr = reg.get_top_interactions(n=20, method="correlation")

# Rank by mutual information
by_mi = reg.get_top_interactions(n=20, method="mutual_information")

# Rank by combined score
by_combined = reg.get_top_interactions(n=20, method="combined")
```

## Analyzing Results

### Summary Statistics

```python
# Print summary
reg.summarize()

# Export to CSV
reg.to_csv("regression_results.csv")
```

### Visualizing Correlations

```python
import matplotlib.pyplot as plt
import numpy as np

# Get all correlations
correlations = reg.calc_linear_correlation()

# Plot distribution
values = list(correlations.values())
plt.figure(figsize=(10, 6))
plt.hist(values, bins=50, edgecolor='black')
plt.xlabel('Pearson Correlation')
plt.ylabel('Count')
plt.title('Distribution of Contact-CV Correlations')
plt.axvline(0, color='gray', linestyle='--')
plt.axvline(0.4, color='red', linestyle='--', alpha=0.5)
plt.axvline(-0.4, color='red', linestyle='--', alpha=0.5)
plt.savefig('correlation_distribution.png', dpi=150)
plt.show()
```

### Scatter Plots for Top Contacts

```python
# Get top contact
top_contact = reg.get_top_interactions(n=1, method="correlation")[0]
contact_name, r = top_contact

# Get contact scores per frame
contact_scores = reg.get_contact_time_series(contact_name)

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(contact_scores, rmsd, alpha=0.5, s=10)
plt.xlabel('Contact Score')
plt.ylabel('RMSD (Å)')
plt.title(f'{contact_name}\nr = {r:.4f}')
plt.savefig('top_contact_scatter.png', dpi=150)
plt.show()
```

## Multiple CVs

### Analyzing with Different CVs

```python
# RMSD analysis
rmsd = extract_rmsd(universe, "protein and name CA")
reg_rmsd = RegressionAnalyzer(result, target_values=rmsd)

# Distance analysis
dist = extract_distance(universe, "resid 1-50", "resid 100-150")
reg_dist = RegressionAnalyzer(result, target_values=dist)

# Compare results
top_rmsd = set(n for n, _ in reg_rmsd.get_top_interactions(n=20))
top_dist = set(n for n, _ in reg_dist.get_top_interactions(n=20))

# Contacts important for both
common = top_rmsd & top_dist
print(f"Contacts important for both CVs: {len(common)}")
```

## Best Practices

### 1. CV Selection

- Choose CVs that capture the conformational change of interest
- Try multiple CVs to get a complete picture
- Normalize CVs for fair comparison

### 2. Statistical Significance

```python
# Check for sufficient sampling
print(f"Frames analyzed: {result.n_frames}")
# Recommend at least 100-500 frames for reliable statistics

# Check correlation significance
from scipy import stats
r, p_value = stats.pearsonr(contact_scores, rmsd)
print(f"r = {r:.4f}, p-value = {p_value:.2e}")
```

### 3. Multiple Testing Correction

When analyzing many contacts, apply correction:

```python
from statsmodels.stats.multitest import multipletests

# Get all p-values
p_values = [stats.pearsonr(reg.get_contact_time_series(n), rmsd)[1]
            for n in correlations.keys()]

# Apply Benjamini-Hochberg correction
reject, corrected_p, _, _ = multipletests(p_values, method='fdr_bh')
```

## Next Steps

- [Visualization](visualization.md) - Visualize key interactions
- [Shared Network Analysis](shared-network.md) - Compare with conserved contacts
- [PTP Example](../examples/ptp-analysis.md) - Complete analysis workflow
