# Trajectory Analysis

Analyze molecular dynamics trajectories to identify dynamic contacts and their occupancies.

## Overview

Trajectory analysis detects contacts across multiple frames, calculating:

- **Occupancy**: Fraction of frames where contact exists
- **Average distance**: Mean distance when contact is present
- **Score**: Continuous score (sigmoid mode) or binary presence

## Basic Trajectory Analysis

### Analyzing a Trajectory

```python
from kinship.contacts import ContactAnalyzer

# Create analyzer (sigmoid recommended for trajectories)
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze full trajectory
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
)

print(f"Frames analyzed: {result.n_frames}")
print(f"Unique contacts: {result.n_interactions}")
```

### Frame Striding

```python
# Analyze every Nth frame for faster processing
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
    stride=5,         # Every 5th frame
)
```

### Residue Range Selection

```python
# Analyze only specific residue range
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
    first_res=10,     # Start at residue 10
    last_res=200,     # End at residue 200
)
```

## Working with Occupancies

### Filtering by Occupancy

```python
# Get contacts present in >50% of frames
stable_contacts = result.filter_by_occupancy(min_occupancy=0.5)

# Get highly stable contacts
very_stable = result.filter_by_occupancy(min_occupancy=0.8)

print(f"Contacts with >50% occupancy: {stable_contacts.n_interactions}")
print(f"Contacts with >80% occupancy: {very_stable.n_interactions}")
```

### Viewing Occupancy Distribution

```python
import matplotlib.pyplot as plt

# Get occupancies
occupancies = [i.occupancy for i in result.interactions]

# Plot distribution
plt.figure(figsize=(10, 6))
plt.hist(occupancies, bins=50, edgecolor='black')
plt.xlabel('Occupancy')
plt.ylabel('Count')
plt.title('Contact Occupancy Distribution')
plt.axvline(0.5, color='red', linestyle='--', label='50% threshold')
plt.legend()
plt.savefig('occupancy_distribution.png', dpi=150)
plt.show()
```

### Time-Resolved Analysis

```python
# Get contact presence per frame
df = result.to_dataframe()

# For a specific contact
contact_key = "SER-50-A_GLU-100-A_hbond"
if contact_key in df['contact_id'].values:
    contact_data = df[df['contact_id'] == contact_key]
    print(f"Occupancy: {contact_data['occupancy'].values[0]:.2%}")
```

### Per-Frame Scores for Specific Contacts

Use `get_scores_for_contact()` to retrieve the score time-series for a specific interaction:

```python
# Get scores by residue numbers
scores = result.get_scores_for_contact(res1_num=50, res2_num=100)

if scores is not None:
    print(f"Mean score: {scores.mean():.3f}")
    print(f"Frames present: {(scores > 0).sum()} / {len(scores)}")
    
    # Plot score over time
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.plot(scores.values)
    plt.xlabel('Frame')
    plt.ylabel('Contact Score')
    plt.title('Contact SER50-GLU100 Over Trajectory')
    plt.savefig('contact_timeseries.png', dpi=150)
```

Search by residue names and interaction type:

```python
# Get scores by residue names
scores = result.get_scores_for_contact(
    res1_name='SER', res1_num=50,
    res2_name='GLU', res2_num=100,
    interaction_type='hbond'
)

# Works with either residue order
scores = result.get_scores_for_contact(
    res1_num=100, res2_num=50  # Order doesn't matter
)
```

## Scoring Methods

### Binary Scoring

Contact is present (1.0) or absent (0.0) based on distance cutoff:

```python
analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze(topology, trajectory)

# Occupancy = fraction of frames with contact
for interaction in result.interactions[:5]:
    print(f"{interaction}: occupancy = {interaction.occupancy:.2%}")
```

### Sigmoid Scoring

Continuous score based on distance:

```python
analyzer = ContactAnalyzer(
    scoring="sigmoid",
    midpoint=4.0,    # Score = 0.5 at this distance
    steepness=5.0,   # Sharpness of transition
)

result = analyzer.analyze(topology, trajectory)

# Score represents average strength across frames
for interaction in result.interactions[:5]:
    print(f"{interaction}: avg_score = {interaction.occupancy:.3f}")
```
```

## Memory-Efficient Analysis

### Large Trajectories

For very large trajectories, use frame striding:

```python
# Analyze with stride to reduce computation
result = analyzer.analyze(
    "system.prmtop",
    "large_trajectory.dcd",
    stride=10,  # Skip frames to reduce computation
)
```

### Fast Mode

Use fast mode for vectorized trajectory analysis:

```python
# Fast mode (default) uses vectorized distance calculations
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
    fast=True,  # Default: faster but simplified detection
    n_jobs=4,   # Frame-level processes; needs on-disk trajectory files
)

# Detailed mode detects all interaction types precisely
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
    fast=False,  # Slower but more accurate
)
```

## Comparing Trajectories

### Multiple Systems

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze wild-type
wt_result = analyzer.analyze(
    "wt.prmtop", "wt_trajectory.dcd"
)

# Analyze mutant
mut_result = analyzer.analyze(
    "mut.prmtop", "mut_trajectory.dcd"
)

# Compare occupancies
wt_contacts = {f"{i.endpoint1.number}-{i.endpoint2.number}": i.occupancy 
               for i in wt_result.interactions}
mut_contacts = {f"{i.endpoint1.number}-{i.endpoint2.number}": i.occupancy 
                for i in mut_result.interactions}

# Find contacts that changed
for key in wt_contacts:
    if key in mut_contacts:
        diff = mut_contacts[key] - wt_contacts[key]
        if abs(diff) > 0.3:  # 30% change threshold
            print(f"{key}: WT={wt_contacts[key]:.2%}, "
                  f"MUT={mut_contacts[key]:.2%}, Δ={diff:+.2%}")
```

## Saving Trajectory Results

### HDF5 Format (Recommended)

```python
from kinship.core import serialization

# Save (compressed, efficient for large data)
serialization.save_hdf5(result, "trajectory_contacts.h5")

# Load
loaded = serialization.load_hdf5("trajectory_contacts.h5")
```

### JSON Format

```python
# Save (human-readable)
serialization.save_json(result, "trajectory_contacts.json")

# Load
loaded = serialization.load_json("trajectory_contacts.json")
```

### CSV Export

```python
# Export to CSV for external analysis
df = result.to_dataframe()
df.to_csv("contacts.csv", index=False)

# Export only high-occupancy contacts
stable = result.filter_by_occupancy(min_occupancy=0.5)
stable.to_dataframe().to_csv("stable_contacts.csv", index=False)
```

## Integration with Regression Analysis

Trajectory results can be used with regression analysis to identify contacts correlated with conformational changes:

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import RegressionAnalyzer
from kinship.analysis.collective_variables import extract_rmsd

# 1. Analyze trajectory
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("system.prmtop", "trajectory.dcd")

# 2. Extract collective variable
rmsd = extract_rmsd(analyzer.universe, selection="protein and name CA")

# 3. Correlate contacts with RMSD
regression = RegressionAnalyzer(result, target_values=rmsd)
correlations = regression.calc_linear_correlation()

# 4. Get top correlated contacts
top_contacts = regression.get_top_interactions(n=20, method="correlation")
for name, r in top_contacts:
    print(f"{name}: r = {r:+.4f}")
```

See [Regression Analysis](regression.md) for more details.

## Next Steps

- [Regression Analysis](regression.md) - Correlate contacts with CVs
- [Visualization](visualization.md) - Visualize trajectory contacts
- [PTP Example](../examples/ptp-analysis.md) - Complete workflow example
