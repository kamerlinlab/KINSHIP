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
- [Shared Network Analysis](kin.md) - Compare with conserved contacts
- [PTP Example](../examples/ptp-analysis.md) - Complete analysis workflow


<!-- MERGE: content below is from classification.md; to be reworked in phase 3 -->

# Classification Analysis (KIF-style)

Identify interactions that discriminate between conformational states using statistical methods.

## Overview

The classification analysis module implements the KIF (Key Interactions Finder) approach for binary state discrimination:

1. **Multi-trajectory Analysis**: Analyze contacts from trajectories in different conformational states
2. **Distribution Comparison**: Compare contact score distributions between states
3. **Statistical Metrics**: Jensen-Shannon distance and mutual information
4. **Ranking**: Identify contacts that best discriminate states

## When to Use Classification vs Regression

| Analysis | Use When | Target Variable |
|----------|----------|-----------------|
| **Regression** | Correlating with continuous changes (RMSD, distance) | Continuous (float) |
| **Classification** | Discriminating between discrete states (open/closed, bound/apo) | Categorical (2 states) |

## Basic Workflow

### Complete Example

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

# Step 1: Analyze trajectories for each conformational state
analyzer = ContactAnalyzer(scoring="sigmoid")

# State A trajectory (e.g., closed conformation)
state_a_result = analyzer.analyze(
    "closed.gro",
    "closed.xtc",
)

# State B trajectory (e.g., open conformation)
state_b_result = analyzer.analyze(
    "open.gro",
    "open.xtc",
)

# Step 2: Create classification analyzer
classifier = ClassificationAnalyzer(
    results={"Closed": state_a_result, "Open": state_b_result},
    class_names=["Closed", "Open"]
)

# Step 3: Calculate Jensen-Shannon distances
js_distances = classifier.calc_js_distances()

# Step 4: Calculate mutual information
mi_scores = classifier.calc_mutual_information()

# Step 5: Get top discriminating interactions
top_10 = classifier.get_top_interactions(n=10, method="js_distance")
print("\nTop 10 state-discriminating interactions:")
for name, score in top_10:
    print(f"  {name}: JS={score:.4f}")

# Step 6: Print summary
classifier.summarize()
```

## ClassificationAnalyzer

### Initialization

```python
from kinship.analysis import ClassificationAnalyzer

classifier = ClassificationAnalyzer(
    results={
        "StateA": contact_result_a,  # ContactResult from trajectory A
        "StateB": contact_result_b,  # ContactResult from trajectory B
    },
    class_names=["StateA", "StateB"],
    out_dir="output/",          # Optional: save results to files
    scale_features=True,        # MinMax scale features (recommended)
)
```

### Requirements

- Exactly **two classes** (binary classification)
- Each ContactResult must have `scores` DataFrame (from trajectory analysis)
- Class names in `results` dict must match `class_names` list

## Statistical Methods

### Jensen-Shannon Distance

Measures how different the probability distributions of contact scores are between the two states.

```python
# Calculate JS distances for all contacts
js_distances = classifier.calc_js_distances(
    kde_bandwidth=0.02,    # Bandwidth for kernel density estimation
    save_result=True,      # Save to CSV if out_dir is set
)

# JS distance ranges from 0 to 1:
# - 0: Identical distributions (contact behaves same in both states)
# - 1: Completely different distributions (perfect discriminator)
```

**How it works:**

1. Features are scaled to [0, 1] range
2. Kernel Density Estimation (KDE) builds probability distributions
3. Jensen-Shannon divergence measures distribution difference

### Mutual Information

Measures how much knowing the contact score tells you about which state a frame belongs to.

```python
# Calculate mutual information for all contacts
mi_scores = classifier.calc_mutual_information(save_result=True)

# Higher values = more informative for classification
```

## Retrieving Results

### Top Discriminating Interactions

```python
# By Jensen-Shannon distance
top_js = classifier.get_top_interactions(n=10, method="js_distance")
# or
top_js = classifier.get_top_interactions(n=10, method="js")

# By mutual information
top_mi = classifier.get_top_interactions(n=10, method="mutual_info")
# or
top_mi = classifier.get_top_interactions(n=10, method="mi")
```

### Bottom Interactions (Invariant)

Find contacts that do NOT discriminate states (potential controls):

```python
bottom_10 = classifier.get_bottom_interactions(n=10, method="js_distance")
print("\nContacts that behave similarly in both states:")
for name, score in bottom_10:
    print(f"  {name}: JS={score:.4f}")
```

### Per-Class Statistics

Get detailed statistics for a specific contact:

```python
stats = classifier.get_class_statistics("GLU-50:LYS-100:SB")

for state_name, data in stats.items():
    print(f"\n{state_name}:")
    print(f"  Mean score: {data['mean']:.3f}")
    print(f"  Std: {data['std']:.3f}")
    print(f"  Min: {data['min']:.3f}")
    print(f"  Max: {data['max']:.3f}")
    print(f"  Occupancy: {data['occupancy']:.1%}")
```

## Exporting Results

### To DataFrame

```python
df = classifier.to_dataframe()
print(df.head())

# Columns include:
# - feature: Contact name
# - js_distance: Jensen-Shannon distance
# - mutual_information: MI score
# - occupancy_StateA: Fraction of frames with contact in State A
# - occupancy_StateB: Fraction of frames with contact in State B
```

### To CSV

```python
classifier.to_csv("classification_results.csv")
```

### Summary Report

```python
classifier.summarize()
```

Output:
```
============================================================
Classification Analysis Summary
============================================================
Classes: Closed vs Open
Frames per class: Closed=1000, Open=1000
Total features: 245

Top 5 by Jensen-Shannon Distance:
  ARG-45:ASP-120:SB: JS=0.8234
    Closed: mean=0.892, occ=95.2%
    Open: mean=0.123, occ=12.4%
  ...

Top 5 by Mutual Information:
  ARG-45:ASP-120:SB: MI=0.4521
  ...
============================================================
```

## Convenience Function

For quick analysis:

```python
from kinship.analysis import analyze_classification

classifier = analyze_classification(
    results={"A": result_a, "B": result_b},
    class_names=["A", "B"],
    methods=["js_distance", "mutual_info"],  # Which methods to run
    out_dir="output/",  # Optional output directory
)

# Results are already calculated
print(classifier.js_distances)
```

## Example: Protonation State Discrimination

Identify contacts that differ between CYM (deprotonated) and CSP (protonated) cysteine states:

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

# Analyze trajectories
analyzer = ContactAnalyzer(scoring="sigmoid")
cym_result = analyzer.analyze("cym.gro", "cym_traj.xtc")
csp_result = analyzer.analyze("csp.gro", "csp_traj.xtc")

# Classification analysis
classifier = ClassificationAnalyzer(
    results={"CYM": cym_result, "CSP": csp_result},
    class_names=["CYM", "CSP"],
    out_dir="protonation_analysis/"
)

# Calculate all metrics
js = classifier.calc_js_distances(save_result=True)
mi = classifier.calc_mutual_information(save_result=True)

# Get top discriminators
print("\nContacts most affected by protonation state:")
for name, score in classifier.get_top_interactions(10, "js"):
    stats = classifier.get_class_statistics(name)
    print(f"\n{name}: JS={score:.4f}")
    print(f"  CYM: occ={stats['CYM']['occupancy']:.1%}, mean={stats['CYM']['mean']:.3f}")
    print(f"  CSP: occ={stats['CSP']['occupancy']:.1%}, mean={stats['CSP']['mean']:.3f}")

# Export full results
classifier.to_csv("protonation_discriminators.csv")
```

## Tips and Best Practices

!!! tip "Ensure Comparable Trajectories"
    Both trajectories should have similar sampling (number of frames, equilibration).
    Large differences in trajectory length can bias results.

!!! tip "Use Sigmoid Scoring"
    For classification analysis, sigmoid scoring provides continuous values
    that better capture subtle differences between states.

!!! tip "Check Both Metrics"
    JS distance and mutual information may rank contacts differently.
    High JS distance with low MI may indicate noisy discrimination.

!!! warning "Binary Classification Only"
    The current implementation supports exactly 2 classes.
    For multi-class problems, perform pairwise comparisons.

## See Also

- [Regression Analysis](kif.md) - For continuous target variables
- [Trajectory Analysis](trajectory.md) - For analyzing MD trajectories
- [API Reference: Analysis Module](../api/analysis.md) - Full API documentation
