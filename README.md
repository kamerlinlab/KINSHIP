# KINSHIP - Unified Protein Interaction Network Analysis

KINSHIP is a unified Python package that combines the capabilities of [KIN (Key Interaction Networks)](https://github.com/kamerlinlab/KIN) and [KIF (Key Interactions Finder)](https://github.com/kamerlinlab/KIF) in an object-oriented framework for analyzing protein interaction networks.

## Overview

KINSHIP provides a class-based system for analyzing non-covalent interaction networks in proteins with two complementary approaches:

- **Contact Analysis**: Detect 6 types of molecular interactions with binary or continuous scoring
- **KIN Analysis**: Identify evolutionarily conserved interactions across protein families
- **KIF Analysis**: Identify key interactions that regulate conformational changes
- **Regression Analysis**: Statistical methods to correlate interactions with collective variables

## Key Features

**Object-Oriented Design**: Clean class hierarchy with `InteractionNetwork` base class and specialized `KINNetwork` and `KIFNetwork` subclasses

**Comprehensive Contact Detection**: 
- 6 interaction types: salt bridges, hydrogen bonds, hydrophobic, π-π stacking, cation-π, van der Waals
- Binary (presence/absence) or sigmoid (distance-based continuous) scoring
- Full trajectory support with MDAnalysis

**Statistical Analysis**:
- Linear (Pearson) correlation between contacts and collective variables
- Mutual information for non-linear relationships
- No separate target files needed - extract CVs directly from trajectories

**Visualization Support**: Generate PyMOL and ChimeraX scripts to visualize results on 3D structures

## Installation

### Requirements
- Python 3.10 or higher
- MDAnalysis, NumPy, Pandas, SciPy, scikit-learn, NetworkX

### Install from source

```bash
git clone https://github.com/DYehorova/KINSHIP.git
cd KINSHIP
pip install -e .
```

## Quick Start

### Example 1: Contact Analysis (Single Structure)

Analyze non-covalent interactions in a PDB file:

```python
from kinship.contacts import ContactAnalyzer, InteractionType

# Create analyzer with binary scoring (contact present/absent)
analyzer = ContactAnalyzer(scoring="binary")

# Analyze a single structure
result = analyzer.analyze("protein.pdb")

print(f"Detected {result.n_interactions} interactions")

# Filter by interaction type
hbonds = result.filter_by_type([InteractionType.HBOND])
print(f"Hydrogen bonds: {hbonds.n_interactions}")

# Convert to DataFrame for easy viewing
df = result.to_dataframe()
print(df.head())

# Save results
from kinship.contacts import serialization
serialization.to_json(result, "contacts.json")
```

### Example 2: Trajectory Analysis with Continuous Scoring

Analyze an MD trajectory with sigmoid (continuous) scoring:

```python
from kinship.contacts import ContactAnalyzer

# Create analyzer with sigmoid scoring (distance-based continuous scores)
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze trajectory
result = analyzer.analyze_trajectory(
    topology="protein.prmtop",
    trajectory="trajectory.dcd",
    start=0,
    stop=1000,
    step=10  # Every 10th frame
)

print(f"Analyzed {result.n_frames} frames")
print(f"Total unique contacts: {result.n_interactions}")

# Filter by occupancy (fraction of frames where contact exists)
high_occupancy = result.filter_by_occupancy(min_occupancy=0.5)
print(f"Contacts with >50% occupancy: {high_occupancy.n_interactions}")

# Get occupancy for each contact
occupancies = result.get_occupancies()

# Save for later analysis
from kinship.contacts import serialization
serialization.to_hdf5(result, "trajectory_contacts.h5")
```

### Example 3: Regression Analysis (Correlating Contacts with CVs)

Identify interactions that correlate with conformational changes:

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import RegressionAnalyzer
from kinship.analysis.collective_variables import extract_rmsd, extract_distance

# Step 1: Analyze trajectory contacts
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze_trajectory("protein.prmtop", "trajectory.dcd")

# Step 2: Extract collective variable directly from trajectory
# No separate file needed!
rmsd = extract_rmsd(
    analyzer.universe, 
    selection="protein and name CA"
)

# Or extract a distance between domains
distance = extract_distance(
    analyzer.universe,
    selection1="resid 1-50 and name CA",
    selection2="resid 100-150 and name CA"
)

# Step 3: Statistical analysis
reg = RegressionAnalyzer(result, target_values=rmsd)

# Calculate linear (Pearson) correlations
correlations = reg.calc_linear_correlation()

# Calculate mutual information (captures non-linear relationships)
mi = reg.calc_mutual_information()

# Get top interactions by correlation
top_10 = reg.get_top_interactions(n=10, method="correlation")
print("\nTop 10 interactions correlated with RMSD:")
for name, score in top_10:
    print(f"  {name}: r = {score:+.4f}")

# Export full results
reg.to_csv("regression_results.csv")

# Print summary
reg.summarize()
```

### Example 4: Loading Legacy KIN/KIF Files

Load contact files from the original KIN and KIF packages:

```python
from kinship.contacts.legacy_loaders import load_legacy, load_kin_pdb, load_kif

# Auto-detect format
result = load_legacy("contacts.csv")  # Works with KIN_PDB, KIN_MD, or KIF formats

# Or load specific format
kin_result = load_kin_pdb("kin_contacts.txt")
kif_result = load_kif("kif_contacts.csv")

# Convert to network for further analysis
network = result.to_network(name="Loaded Network")
print(network.summarize())
```

### Example 5: Network Analysis

Convert contacts to a network for graph-based analysis:

```python
from kinship.contacts import ContactAnalyzer

# Analyze structure
analyzer = ContactAnalyzer()
result = analyzer.analyze("protein.pdb")

# Convert to network
network = result.to_network(name="ProteinNetwork")

# Get summary
summary = network.analyze()
print(f"Residues: {summary['n_residues']}")
print(f"Interactions: {summary['n_interactions']}")

# Find interaction partners for a residue
partners = network.get_partners("SER-50-A")
print(f"SER-50-A interacts with: {partners}")

# Convert to NetworkX for advanced analysis
import networkx as nx
G = network.to_networkx()

# Calculate centrality
centrality = nx.betweenness_centrality(G)
top_residues = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:5]
print("Most central residues:", top_residues)
```

### Example 6: Collective Variable Extraction

Extract various collective variables from trajectories:

```python
from MDAnalysis import Universe
from kinship.analysis.collective_variables import (
    extract_rmsd,
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
    normalize_cv
)

u = Universe("topology.prmtop", "trajectory.dcd")

# RMSD to first frame
rmsd = extract_rmsd(u, selection="protein and name CA")

# Distance between two selections
dist = extract_distance(u, "resid 50 and name CA", "resid 150 and name CA")

# Angle between three points
angle = extract_angle(u, "resid 10", "resid 50", "resid 90")

# Dihedral angle
phi = extract_dihedral(
    u,
    "resid 49 and name C",
    "resid 50 and name N",
    "resid 50 and name CA",
    "resid 50 and name C"
)

# Radius of gyration (compactness)
rog = extract_radius_of_gyration(u, selection="protein")

# Custom CV with user-defined function
def z_position(universe):
    return universe.select_atoms("protein").center_of_mass()[2]

z_com = extract_custom(u, z_position)

# Normalize any CV
rmsd_normalized = normalize_cv(rmsd, method="minmax")  # Scale to [0, 1]
```

### Example 3: Combined KIN + KIF Analysis

```python
from kinship import KINSHIPNetwork, Interaction

# Create network with both capabilities
network = KINSHIPNetwork(name="MyProtein", use_kin=True, use_kif=True)

# Add structures for KIN analysis
network.add_structure("1ABC", structure1_interactions)
network.add_structure("2DEF", structure2_interactions)

# Add trajectory data for KIF analysis
network.set_target_type("continuous")
for frame_idx in range(n_frames):
    network.add_frame_interactions(frame_interactions[frame_idx], target_values[frame_idx])

# Perform combined analysis
results = network.analyze()

# Compare conserved vs functionally important interactions
conserved = network.find_conserved_interactions()
top_important = network.get_top_interactions(n=20)

# Generate visualizations for both
network.visualize("output.py", analysis_type="both")
```

## Architecture

KINSHIP uses a modular architecture with specialized components:

```
kinship/
├── contacts/              # Contact detection and analysis
│   ├── ContactAnalyzer    # Main analyzer class
│   ├── ContactResult      # Results container
│   ├── InteractionType    # Enum of 6 interaction types
│   ├── Scorers            # BinaryScorer, SigmoidScorer
│   ├── Detectors          # 6 specialized detectors
│   ├── legacy_loaders     # Load KIN/KIF format files
│   └── serialization      # JSON, Pickle, HDF5 I/O
│
├── analysis/              # Statistical analysis
│   ├── RegressionAnalyzer # Correlation & mutual information
│   └── collective_variables  # CV extraction utilities
│
├── core/                  # Core network classes
│   ├── InteractionNetwork # Abstract base class
│   ├── SimpleInteractionNetwork
│   └── KINSHIPNetwork     # Unified interface
│
├── kin/                   # KIN-specific analysis
│   └── KINNetwork         # Conserved network analysis
│
└── kif/                   # KIF-specific analysis
    └── KIFNetwork         # Conformational change analysis
```

### Core Classes

**Contact Analysis:**
- **`ContactAnalyzer`**: Main class for detecting interactions from structures/trajectories
- **`ContactResult`**: Container for analysis results with filtering and export methods
- **`InteractionType`**: Enum with SALT_BRIDGE, HBOND, HYDROPHOBIC, PI_PI, CATION_PI, VDW

**Statistical Analysis:**
- **`RegressionAnalyzer`**: Calculate correlation and mutual information between contacts and CVs

**Network Classes:**
- **`InteractionNetwork`**: Abstract base class with common functionality
- **`KINNetwork`**: Specialized class for conserved interaction analysis
- **`KIFNetwork`**: Specialized class for conformational change analysis
- **`KINSHIPNetwork`**: Unified class combining KIN and KIF capabilities

## API Reference

### ContactAnalyzer

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(
    scoring="binary",        # "binary" or "sigmoid"
    interaction_types=None,  # List of InteractionType, or None for all
    min_seq_separation=3,    # Minimum residue separation
    max_ca_distance=20.0,    # Pre-filter by CA distance
)

# Single structure
result = analyzer.analyze("structure.pdb")

# Trajectory
result = analyzer.analyze_trajectory(
    topology="topology.prmtop",
    trajectory="trajectory.dcd",
    start=0,          # First frame
    stop=None,        # Last frame (None = end)
    step=1,           # Frame stride
    selection="protein"
)
```

### ContactResult

```python
# Properties
result.n_interactions      # Number of unique interactions
result.n_frames            # Number of frames analyzed
result.interactions        # List of DetectedInteraction objects
result.scores              # DataFrame of scores (frames × interactions)

# Methods
result.get_occupancies()   # Dict of interaction → occupancy
result.filter_by_occupancy(min_occupancy=0.5)
result.filter_by_type([InteractionType.HBOND, InteractionType.SALT_BRIDGE])
result.to_dataframe()      # Summary DataFrame
result.to_network()        # Convert to InteractionNetwork
result.to_kif_network(target_values)  # Convert to KIFNetwork
```

### RegressionAnalyzer

```python
from kinship.analysis import RegressionAnalyzer

reg = RegressionAnalyzer(
    contact_result=result,
    target_values=rmsd,      # 1D numpy array, one per frame
    scale_features=True,     # MinMax scale features
    out_dir="output/"        # Optional output directory
)

# Calculate statistics
correlations = reg.calc_linear_correlation()  # Pearson correlation
mi = reg.calc_mutual_information()            # Mutual information

# Get ranked interactions
top_10 = reg.get_top_interactions(n=10, method="correlation")
bottom_10 = reg.get_bottom_interactions(n=10, method="correlation")

# Export
reg.to_dataframe()
reg.to_csv("results.csv")
reg.summarize()
```

### Collective Variables

```python
from kinship.analysis.collective_variables import (
    extract_rmsd,
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
    normalize_cv
)

# All functions return numpy arrays with one value per frame
rmsd = extract_rmsd(universe, selection="protein and name CA")
dist = extract_distance(universe, sel1, sel2)
angle = extract_angle(universe, sel1, sel2, sel3)
dihedral = extract_dihedral(universe, sel1, sel2, sel3, sel4)
rog = extract_radius_of_gyration(universe, selection="protein")

# Custom CV
custom = extract_custom(universe, lambda u: u.atoms.center_of_mass()[2])

# Normalize
normalized = normalize_cv(values, method="minmax")  # or "zscore"
```

### Legacy File Loading

```python
from kinship.contacts.legacy_loaders import (
    load_legacy,     # Auto-detect format
    load_kin_pdb,    # KIN PDB contact format
    load_kin_md,     # KIN MD contact format
    load_kif,        # KIF continuous score format
)

result = load_legacy("contacts.csv")  # Auto-detects format
```

### Serialization

```python
from kinship.contacts import serialization

# Save
serialization.to_json(result, "contacts.json")
serialization.to_pickle(result, "contacts.pkl")
serialization.to_hdf5(result, "contacts.h5")  # Best for large trajectories

# Load
result = serialization.from_json("contacts.json")
result = serialization.from_pickle("contacts.pkl")
result = serialization.from_hdf5("contacts.h5")
```

## Examples

See the `examples/` directory for complete working examples:

- `example_kin_usage.py`: KIN analysis workflow
- `example_kif_usage.py`: KIF analysis workflow
- `example_combined_usage.py`: Combined KIN + KIF workflow
- `example_legacy_loading.py`: Loading legacy format files

Run an example:

```bash
cd examples
python example_combined_usage.py
```

## Comparison with Original Packages

| Feature | KIN | KIF | KINSHIP |
|---------|-----|-----|---------|
| Architecture | Functional | Functional | Object-oriented |
| Contact detection | External (PyContact) | External (PyContact) | Built-in (MDAnalysis) |
| Interaction types | 4 | 4 | 6 |
| Scoring | Binary | Continuous | Both |
| Target values | File-based | File-based | MDAnalysis integration |
| Statistical methods | - | Correlation, MI, ML | Correlation, MI |
| Serialization | CSV | CSV | JSON, Pickle, HDF5 |

### Advantages of KINSHIP
1. **No external dependencies for contact detection** - Uses MDAnalysis directly
2. **Unified interface** for both analysis types
3. **Object-oriented design** for easier extension
4. **Built-in CV extraction** - No separate target files needed
5. **Multiple serialization formats** including HDF5 for large datasets
6. **6 interaction types** vs 4 in original packages

## Citation

If you use KINSHIP in your research, please cite:

**For KIN functionality:**
- Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks: Identifying Evolutionarily Conserved Non-Covalent Interaction Networks Across Protein Families"

**For KIF functionality:**
- Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes"

## License

This software is published under a GNU General Public License v2.0.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Authors

- Dariia Yehorova (dyehorova3@gatech.edu)
- Rory M. Crean (rory.crean@kemi.uu.se)

## Acknowledgments

This package unifies and builds upon the excellent work done in the original KIN and KIF packages by the Kamerlin Lab.