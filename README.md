# KINSHIP - Unified Protein Interaction Network Analysis

KINSHIP is a unified Python package that combines the capabilities of [KIN (Key Interaction Networks)](https://github.com/kamerlinlab/KIN) and [KIF (Key Interactions Finder)](https://github.com/kamerlinlab/KIF) in an object-oriented framework for analyzing protein interaction networks.

## Overview

KINSHIP provides a comprehensive system for analyzing non-covalent interaction networks in proteins with complementary approaches:

| Analysis Type | Description | Origin |
|--------------|-------------|--------|
| **Contact Analysis** | Detect 6 types of molecular interactions with binary or continuous scoring | Core |
| **Shared Network (KIN)** | Identify evolutionarily conserved interactions across protein families using MSA-based alignment | KIN |
| **Regression Analysis (KIF)** | Identify key interactions correlated with continuous collective variables | KIF |
| **Classification Analysis (KIF)** | Identify interactions that discriminate between conformational states | KIF |
| **Ligand Analysis** | Protein-ligand interactions with AP-Net SAPT0 energy decomposition | Extended |
| **Network Operations** | Set operations (union, intersection, difference) on contact networks | Extended |

## Key Features

### Comprehensive Contact Detection
- **6 interaction types**: salt bridges, hydrogen bonds, hydrophobic, π-π stacking, cation-π, van der Waals
- **Binary scoring**: Presence/absence (KIN-style)
- **Sigmoid scoring**: Distance-based continuous (KIF-style)
- **Full trajectory support** with MDAnalysis

### KIN-style Conservation Analysis
- **MSA-based alignment**: MUSCLE integration for sequence alignment
- **Multi-structure comparison**: Analyze contacts across homologous proteins
- **Conservation metrics**: Quantify interaction conservation across families
- **Network categories**: Conserved network, unique contacts, missing contacts

### KIF-style Statistical Analysis
- **Regression analysis**: Pearson correlation and mutual information with collective variables
- **Classification analysis**: Jensen-Shannon distance to discriminate conformational states
- **Built-in CV extraction**: RMSD, distances, angles, dihedrals, radius of gyration

### Network Operations
- **Subtraction**: Find contacts in A but not in B (unique contacts)
- **Union**: Combine contacts from multiple networks
- **Intersection**: Find contacts common to all networks
- **Symmetric difference**: Contacts unique to either network

### Ligand Interaction Analysis
- **AP-Net integration**: SAPT0 energy decomposition for protein-ligand contacts
- **Energy components**: Electrostatic, exchange, induction, dispersion
- **Automatic classification**: Hydrogen bonds, π-stacking, hydrophobic, etc.

### Visualization
- **PyMOL scripts**: Network visualization with proper coloring
- **Conservation-weighted edges**: Visualize conservation scores
- **SAPT-based coloring**: Color ligand contacts by energy components

## Installation

### Requirements
- Python 3.10+
- MDAnalysis, NumPy, Pandas, SciPy, scikit-learn, NetworkX
- MUSCLE (for MSA alignment)
- Optional: AP-Net (for ligand analysis)
- Optional: Cython (compiled fast-path contact scoring; `pip install -e ".[fast]"`)

### Install from source

```bash
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP
pip install -e .
```

For faster pair scoring (relevant for longer trajectories), install with a C compiler and Cython, then reinstall:

```bash
pip install -e ".[fast]"
```

`n_jobs` parallelizes trajectory frames for both `fast=True` and `fast=False` when topology and trajectory files are on disk.

## Quick Start

### Example 1: Contact Analysis (Single Structure)

```python
from kinship.contacts import ContactAnalyzer, InteractionType

# Create analyzer with binary scoring
analyzer = ContactAnalyzer(scoring="binary")

# Analyze a single structure
result = analyzer.analyze("protein.pdb")

print(f"Detected {result.n_interactions} interactions")

# Filter by interaction type
hbonds = result.filter_by_type([InteractionType.HBOND])
print(f"Hydrogen bonds: {hbonds.n_interactions}")

# Convert to DataFrame
df = result.to_dataframe()
```

### Example 2: Trajectory Analysis

```python
from kinship.contacts import ContactAnalyzer

# Sigmoid scoring for continuous scores
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze trajectory
result = analyzer.analyze(
    "protein.prmtop",
    "trajectory.dcd",
    stride=10  # Every 10th frame
)

# Filter by occupancy
high_occupancy = result.filter_by_occupancy(min_occupancy=0.5)
print(f"Contacts with >50% occupancy: {high_occupancy.n_interactions}")
```

### Example 3: Shared Network Analysis (KIN-style)

Identify evolutionarily conserved contacts across homologous proteins:

```python
from kinship.kin import SharedNetworkAnalyzer

# Create analyzer
analyzer = SharedNetworkAnalyzer(scoring="binary")

# Analyze multiple structures
result = analyzer.analyze(
    pdb_files=["protein1.pdb", "protein2.pdb", "protein3.pdb"],
    min_structures=2,  # Contact in ≥2 structures = "shared"
    chain="A",
)

# Get highly conserved contacts (present in all structures)
conserved = result.get_highly_conserved(min_fraction=1.0)
print(f"Fully conserved contacts: {len(conserved)}")

# Get contacts shared in ≥80% of structures
shared_80 = result.get_highly_conserved(min_fraction=0.8)

# Export conserved network to PyMOL
result.to_pymol("protein1", "conserved.pml", mode="conserved")

# Export full network with conservation-weighted edges
result.to_pymol("protein1", "full_network.pml", mode="full")

# View summary
print(result.summary())
```

### Example 4: Regression Analysis (KIF-style)

Identify interactions correlated with conformational changes:

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import RegressionAnalyzer
from kinship.analysis.collective_variables import extract_rmsd

# Analyze trajectory
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("protein.prmtop", "trajectory.dcd")

# Extract collective variable
rmsd = extract_rmsd(analyzer.universe, selection="protein and name CA")

# Statistical analysis
reg = RegressionAnalyzer(result, target_values=rmsd)
correlations = reg.calc_linear_correlation()
mi = reg.calc_mutual_information()

# Get top interactions
top_10 = reg.get_top_interactions(n=10, method="correlation")
print("\nTop 10 interactions correlated with RMSD:")
for name, score in top_10:
    print(f"  {name}: r = {score:+.4f}")

reg.summarize()
```

### Example 5: Classification Analysis (KIF-style)

Identify interactions that discriminate between conformational states:

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

# Analyze trajectories for each conformational state
analyzer = ContactAnalyzer(scoring="sigmoid")
state_A = analyzer.analyze("stateA.gro", "stateA.xtc")
state_B = analyzer.analyze("stateB.gro", "stateB.xtc")

# Classification analysis
classifier = ClassificationAnalyzer(
    results={"StateA": state_A, "StateB": state_B},
    class_names=["StateA", "StateB"]
)

# Calculate Jensen-Shannon distance (measures distribution divergence)
js_distances = classifier.calc_js_distances()

# Calculate mutual information
mi = classifier.calc_mutual_information()

# Get top discriminating interactions
top_10 = classifier.get_top_interactions(n=10, method="js_distance")
print("\nTop 10 state-discriminating interactions:")
for name, score in top_10:
    print(f"  {name}: JS={score:.4f}")

# Get per-class statistics for a contact
stats = classifier.get_class_statistics("GLU-50:LYS-100:SB")
for state, data in stats.items():
    print(f"  {state}: mean={data['mean']:.3f}, occupancy={data['occupancy']:.1%}")

classifier.summarize()
```

### Example 6: Network Operations

Compare and combine contact networks:

```python
from kinship.visualization import (
    subtract_networks,
    add_networks,
    intersect_networks,
)

# Find contacts unique to protein A (A - B)
unique_to_A = subtract_networks(result_a, result_b, name_a="ProtA", name_b="ProtB")
print(f"Contacts unique to A: {unique_to_A.n_contacts}")

# Find contacts common to A, B, and C (intersection)
common = intersect_networks(result_a, result_b, result_c)
print(f"Common contacts: {common.n_contacts}")

# Combine all contacts (union)
all_contacts = add_networks(result_a, result_b, result_c)
print(f"Total unique contacts: {all_contacts.n_contacts}")

# Get detailed breakdown
print(unique_to_A.summary())
```

### Example 7: Ligand Interaction Analysis

Analyze protein-ligand interactions with SAPT0 energy decomposition:

```python
from kinship.ligand import LigandInteractionAnalyzer

# Create analyzer
lig_analyzer = LigandInteractionAnalyzer()

# Analyze protein-ligand complex
lig_result = lig_analyzer.analyze(
    pdb_file="complex.pdb",
    ligand_resname="LIG",
    distance_cutoff=4.5,
)

# View interactions with energy breakdown
for interaction in lig_result.interactions:
    print(f"{interaction.protein_residue} - {interaction.ligand_atom}")
    print(f"  Type: {interaction.interaction_type}")
    print(f"  Electrostatic: {interaction.sapt.electrostatic:.2f} kcal/mol")
    print(f"  Dispersion: {interaction.sapt.dispersion:.2f} kcal/mol")
```

## Architecture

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
│   ├── RegressionAnalyzer # KIF-style correlation analysis
│   ├── ClassificationAnalyzer # KIF-style state discrimination
│   └── collective_variables # CV extraction utilities
│
├── kin/                   # KIN-specific analysis
│   ├── SharedNetworkAnalyzer # Conservation analysis
│   └── SharedNetworkResult   # Results with MSA mapping
│
├── alignment/             # Sequence alignment
│   ├── MSAAligner         # MUSCLE interface
│   └── ResidueMapper      # MSA position mapping
│
├── ligand/                # Ligand interaction analysis
│   ├── APNetPredictor     # AP-Net SAPT0 predictions
│   ├── LigandInteractionAnalyzer
│   └── InteractionClassifier
│
├── visualization/         # Output generation
│   ├── pymol_export       # PyMOL script generation
│   └── network_operations # Set operations on networks
│
└── core/                  # Core network classes
    ├── InteractionNetwork # Abstract base class
    ├── KINNetwork         # Conserved network analysis
    └── KIFNetwork         # Conformational analysis
```

## API Reference

### ContactAnalyzer

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(
    scoring="binary",        # "binary" or "sigmoid"
    interaction_types=None,  # List of InteractionType, or None for all
    min_seq_separation=3,    # Minimum residue separation
)

result = analyzer.analyze("structure.pdb")
result = analyzer.analyze("top.prmtop", "traj.dcd", stride=10)
```

### SharedNetworkAnalyzer (KIN)

```python
from kinship.kin import SharedNetworkAnalyzer

analyzer = SharedNetworkAnalyzer(scoring="binary", muscle_exe="muscle")
result = analyzer.analyze(
    pdb_files=["prot1.pdb", "prot2.pdb"],
    min_structures=2,
    chain="A",
)

# Results
conserved = result.get_highly_conserved(min_fraction=0.8)
df = result.to_dataframe()
result.to_pymol("prot1", "network.pml", mode="conserved")
```

### RegressionAnalyzer (KIF)

```python
from kinship.analysis import RegressionAnalyzer

reg = RegressionAnalyzer(contact_result, target_values=rmsd)
correlations = reg.calc_linear_correlation()
mi = reg.calc_mutual_information()
top_10 = reg.get_top_interactions(n=10, method="correlation")
reg.summarize()
```

### ClassificationAnalyzer (KIF)

```python
from kinship.analysis import ClassificationAnalyzer

classifier = ClassificationAnalyzer(
    results={"A": result_a, "B": result_b},
    class_names=["A", "B"]
)
js = classifier.calc_js_distances()
mi = classifier.calc_mutual_information()
top_10 = classifier.get_top_interactions(n=10, method="js_distance")
classifier.summarize()
```

### Network Operations

```python
from kinship.visualization import (
    subtract_networks,
    add_networks,
    intersect_networks,
)

unique = subtract_networks(result_a, result_b)  # A - B
common = intersect_networks(result_a, result_b)  # A ∩ B
combined = add_networks(result_a, result_b)  # A ∪ B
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
    normalize_cv,
)

rmsd = extract_rmsd(universe, selection="protein and name CA")
dist = extract_distance(universe, "resid 10", "resid 100")
rog = extract_radius_of_gyration(universe)
```

### Serialization

```python
from kinship.contacts import serialization

# Save/Load
serialization.to_json(result, "contacts.json")
serialization.to_hdf5(result, "contacts.h5")  # Best for large trajectories

result = serialization.from_json("contacts.json")
result = serialization.from_hdf5("contacts.h5")
```

## Comparison with Original Packages

| Feature | KIN | KIF | KINSHIP |
|---------|-----|-----|---------|
| Architecture | Functional | Functional | Object-oriented |
| Contact detection | Built-in (MDAnalysis) | External (PyContact) | Built-in (MDAnalysis) |
| Interaction types | 6 | 4 | 6 |
| Scoring | Binary | Continuous | Both |
| Target values | - | File-based | MDAnalysis integration |
| Regression analysis | - | Correlation, MI | ✓ Correlation, MI |
| Classification analysis | - | JS distance, MI | ✓ JS distance, MI |
| MSA-based conservation | ✓ | - | ✓ |
| Network operations | Manual | Manual | ✓ Built-in |
| Ligand analysis | - | - | ✓ AP-Net SAPT0 |
| Serialization | CSV | CSV | JSON, Pickle, HDF5 |

## Citation

If you use KINSHIP in your research, please cite:

**For KIN functionality:**
> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks: Identifying Evolutionarily Conserved Non-Covalent Interaction Networks Across Protein Families"

**For KIF functionality:**
> Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes"

**For WatCon functionality:**
> Alfie-Louise R. Brownless, Travis Harrison-Rawn, Shina C. L. Kamerlin; WatCon: A Python Tool for Analysis of Conserved Water Networks Across Protein Families. JACS Au 22 December 2025; 5 (12): 6379–6395. https://doi.org/10.1021/jacsau.5c00447
