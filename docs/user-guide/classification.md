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

- [Regression Analysis](regression.md) - For continuous target variables
- [Trajectory Analysis](trajectory.md) - For analyzing MD trajectories
- [API Reference: Analysis Module](../api/analysis.md) - Full API documentation
