# KINSHIP Contacts Module Architecture

## Overview

The KINSHIP contacts module provides a unified framework for detecting and scoring molecular interactions, combining the approaches from both KIN (discrete/binary scoring) and KIF (continuous/sigmoid scoring).

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              KINSHIP Contacts Module                             │
│                         kinship/contacts/__init__.py                             │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              ContactAnalyzer                                     │
│                         contact_analyzer.py                                      │
│  ┌───────────────────────────────────────────────────────────────────────────┐  │
│  │  Main entry point for contact analysis                                     │  │
│  │                                                                            │  │
│  │  • analyze(structure) → ContactResult                                      │  │
│  │  • analyze_trajectory(topology, trajectory) → ContactResult                │  │
│  │  • Coordinates detectors and scorers                                       │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
│                          │                    │                                  │
│                          ▼                    ▼                                  │
│  ┌────────────────────────────┐    ┌────────────────────────────┐               │
│  │      ContactResult         │    │    Scorer (Strategy)       │               │
│  │  ────────────────────────  │    │  ────────────────────────  │               │
│  │  • interactions: List      │    │  • BinaryScorer            │               │
│  │  • n_interactions: int     │    │  • SigmoidScorer           │               │
│  │  • scoring_type: str       │    │  • get_scorer() factory    │               │
│  │  • filter_by_type()        │    └────────────────────────────┘               │
│  │  • filter_by_occupancy()   │                                                 │
│  │  • to_dataframe()          │                                                 │
│  │  • save() / load()         │                                                 │
│  └────────────────────────────┘                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                    Uses (Composition)  │
          ┌─────────────────────────────┼─────────────────────────────┐
          ▼                             ▼                             ▼
┌──────────────────────┐  ┌─────────────────────────────────────────────────────────┐
│    Serialization     │  │                     Detectors Layer                      │
│  serialization.py    │  │                  detectors/__init__.py                   │
│  ──────────────────  │  │                                                          │
│  • save_json()       │  │  ┌─────────────────────────────────────────────────┐     │
│  • save_pickle()     │  │  │           InteractionDetector (ABC)              │     │
│  • save_hdf5()       │  │  │               detectors/base.py                  │     │
│  • load()            │  │  │  ───────────────────────────────────────────────│     │
│                      │  │  │  Abstract base class defining detector interface │     │
│  Formats:            │  │  │                                                  │     │
│  • .json (readable)  │  │  │  • interaction_type: InteractionType (abstract)  │     │
│  • .pkl (fast)       │  │  │  • detect(universe) → List[DetectedInteraction]  │     │
│  • .h5 (compressed)  │  │  │  • _get_residue_name(universe, res_num) → str    │     │
└──────────────────────┘  │  └─────────────────────────────────────────────────┘     │
                          │                          │                                │
                          │          Inheritance     │                                │
                          │     ┌────────┬───────────┼───────────┬────────┐          │
                          │     ▼        ▼           ▼           ▼        ▼          │
                          │  ┌──────┐ ┌──────┐ ┌─────────┐ ┌──────┐ ┌───────┐        │
                          │  │ Salt │ │ H-   │ │ Hydro-  │ │ Pi-  │ │Cation-│        │
                          │  │Bridge│ │ bond │ │ phobic  │ │  Pi  │ │  Pi   │        │
                          │  └──────┘ └──────┘ └─────────┘ └──────┘ └───────┘        │
                          │                         ▼                                 │
                          │               ┌──────────────────┐                        │
                          │               │  VanDerWaals     │                        │
                          │               │   Detector       │                        │
                          │               └──────────────────┘                        │
                          └───────────────────────────────────────────────────────────┘
│  │                                                                          │    │
│  │  • interaction_type: InteractionType (abstract property)                 │    │
│  │  • detect(universe) → List[DetectedInteraction] (abstract method)        │    │
│  │  • _get_residue_name(universe, res_num) → str (helper)                   │    │
│  └─────────────────────────────────────────────────────────────────────────┘    │
│                                        │                                         │
│                    Inheritance         │                                         │
│           ┌────────────┬───────────────┼───────────────┬────────────┐           │
│           ▼            ▼               ▼               ▼            ▼           │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────┐   │
│  │ SaltBridge   │ │ HydrogenBond │ │ Hydrophobic  │ │  Pi-Pi   │ │ Cation-Pi│   │
│  │  Detector    │ │  Detector    │ │  Detector    │ │ Detector │ │ Detector │   │
│  │              │ │              │ │              │ │          │ │          │   │
│  │ salt_bridge  │ │ hbond.py     │ │ hydrophobic  │ │ pi_pi.py │ │cation_pi │   │
│  │    .py       │ │              │ │    .py       │ │          │ │   .py    │   │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────┘ └──────────┘   │
│           │                                                            │         │
│           └────────────────────────┬───────────────────────────────────┘         │
│                                    ▼                                             │
│                          ┌──────────────────┐                                    │
│                          │  VanDerWaals     │                                    │
│                          │   Detector       │                                    │
│                          │    vdw.py        │                                    │
│                          └──────────────────┘                                    │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                    Uses                │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              Supporting Modules                                  │
│                                                                                  │
│  ┌────────────────────┐  ┌────────────────────┐  ┌─────────────────────────┐    │
│  │  InteractionType   │  │   geometry_utils   │  │    hydrogen_utils       │    │
│  │  ────────────────  │  │   ──────────────   │  │   ─────────────────     │    │
│  │  Enum with 6 types │  │  angle_between_    │  │  get_hydrogens_for_     │    │
│  │                    │  │    vectors()       │  │    donor()              │    │
│  │  • SALT_BRIDGE     │  │                    │  │                         │    │
│  │  • HBOND           │  │  For geometric     │  │  Distance-based H       │    │
│  │  • HYDROPHOBIC     │  │  criteria in       │  │  detection for non-     │    │
│  │  • PI_PI           │  │  pi-pi, cation-pi  │  │  standard naming        │    │
│  │  • CATION_PI       │  │                    │  │                         │    │
│  │  • VDW             │  │                    │  │                         │    │
│  └────────────────────┘  └────────────────────┘  └─────────────────────────┘    │
│   interaction_types.py      geometry_utils.py        hydrogen_utils.py          │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Class Hierarchy

### 1. Entry Point: `ContactAnalyzer`

The main class users interact with. It orchestrates the entire analysis pipeline.

```python
from kinship.contacts import ContactAnalyzer

# Binary scoring (KIN-style)
analyzer = ContactAnalyzer(scoring="binary")

# Sigmoid scoring (KIF-style)
analyzer = ContactAnalyzer(scoring="sigmoid", midpoint=4.0, steepness=5.0)

# Analyze a structure
result = analyzer.analyze("protein.pdb")
```

**Responsibilities:**
- Initialize appropriate scorer (binary or sigmoid)
- Create and manage detector instances
- Coordinate detection across all interaction types
- Aggregate results into `ContactResult`

---

### 2. Result Container: `ContactResult`

Immutable container for analysis results with filtering and export capabilities.

```python
# Filter results
hbonds = result.filter_by_type([InteractionType.HBOND])
strong = result.filter_by_occupancy(min_occupancy=0.8)

# Export for ML
df = result.to_dataframe()
```

**Attributes:**
- `interactions`: List of `DetectedInteraction` objects
- `n_interactions`: Total count
- `scoring_type`: "binary" or "sigmoid"

---

### 3. Scoring Strategy: `Scorer` Classes

Implements the Strategy pattern for interchangeable scoring methods.

```
┌─────────────────────────────────────────────────────┐
│                 <<interface>>                        │
│                   Scorer                             │
│  ─────────────────────────────────────────────────  │
│  + score(distance: float) → float                   │
│  + score_array(distances: ndarray) → float          │
│  + name: str                                         │
└─────────────────────────────────────────────────────┘
                         △
                         │
          ┌──────────────┴──────────────┐
          │                             │
┌─────────────────────┐     ┌─────────────────────┐
│   BinaryScorer      │     │   SigmoidScorer     │
│  ─────────────────  │     │  ─────────────────  │
│  cutoff: 4.5Å       │     │  midpoint: 4.0Å     │
│                     │     │  steepness: 5.0     │
│  Returns 0 or 1     │     │  dist_cutoff: 6.0Å  │
│  based on cutoff    │     │                     │
│                     │     │  Returns continuous │
│                     │     │  value via sigmoid  │
└─────────────────────┘     └─────────────────────┘
```

**Sigmoid Formula:**
$$\text{score}(d) = \frac{1}{1 + e^{k(d - m)}}$$

Where:
- $d$ = distance
- $m$ = midpoint (default 4.0Å)
- $k$ = steepness (default 5.0)

---

### 4. Detector Hierarchy

All detectors inherit from `InteractionDetector` abstract base class.

```
┌─────────────────────────────────────────────────────┐
│              InteractionDetector (ABC)               │
│  ─────────────────────────────────────────────────  │
│  + interaction_type: InteractionType (abstract)     │
│  + detect(universe) → List[DetectedInteraction]     │
│  # _get_residue_name(universe, res_num) → str       │
└─────────────────────────────────────────────────────┘
                         △
                         │
    ┌────────┬───────────┼───────────┬────────┬───────┐
    │        │           │           │        │       │
┌───────┐ ┌───────┐ ┌─────────┐ ┌──────┐ ┌───────┐ ┌─────┐
│ Salt  │ │ H-bond│ │Hydro-   │ │ Pi-Pi│ │Cation-│ │ VdW │
│Bridge │ │       │ │phobic   │ │      │ │  Pi   │ │     │
└───────┘ └───────┘ └─────────┘ └──────┘ └───────┘ └─────┘
```

Each detector encapsulates:
1. **Atom selection criteria** (which atoms to consider)
2. **Geometric criteria** (distances, angles)
3. **Interaction-specific logic** (e.g., ring detection for pi-pi)

---

### 5. Data Classes

```python
@dataclass
class DetectedInteraction:
    """Single detected interaction between two residues."""
    res1_name: str          # e.g., "ARG"
    res1_num: int           # e.g., 45
    res2_name: str          # e.g., "GLU"
    res2_num: int           # e.g., 78
    interaction_type: InteractionType  # e.g., SALT_BRIDGE
    res1_part: str          # "mc", "sc", or "wc"
    res2_part: str          # "mc", "sc", or "wc"
    distance: float         # Angstroms
    occupancy: float        # 0.0 to 1.0
```

---

## Interaction Types

| Type | Description | Key Criteria |
|------|-------------|--------------|
| **SALT_BRIDGE** | Ionic interaction between charged groups | Distance < 4.0Å between charged atoms |
| **HBOND** | Hydrogen bond | D-H···A distance < 3.5Å, angle > 120° |
| **HYDROPHOBIC** | Non-polar interaction | Distance < 4.5Å between hydrophobic residues |
| **PI_PI** | Aromatic stacking | Ring centroid distance < 7.0Å, appropriate angles |
| **CATION_PI** | Cation-aromatic interaction | Cation-ring distance < 6.0Å |
| **VDW** | Van der Waals contact | Distance < sum of VdW radii + 0.5Å |

---

## Design Patterns Used

### 1. **Strategy Pattern** (Scorers)
Allows runtime selection between binary and sigmoid scoring without changing the analyzer code.

```python
# Easy to switch scoring strategies
analyzer_binary = ContactAnalyzer(scoring="binary")
analyzer_sigmoid = ContactAnalyzer(scoring="sigmoid")
```

### 2. **Template Method Pattern** (Detectors)
Base class defines the detection interface; subclasses implement specific logic.

### 3. **Factory Pattern** (get_scorer)
Creates scorer instances based on string identifier.

```python
scorer = get_scorer("sigmoid", midpoint=3.5, steepness=8.0)
```

### 4. **Composition over Inheritance** (ContactAnalyzer)
Analyzer composes detectors and scorers rather than inheriting from them.

---

## Data Flow

```
                    ┌─────────────┐
                    │  PDB/DCD    │
                    │   Files     │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  MDAnalysis │
                    │  Universe   │
                    └──────┬──────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│                   ContactAnalyzer                     │
│  ┌────────────────────────────────────────────────┐  │
│  │           For each InteractionType:            │  │
│  │                                                │  │
│  │  ┌──────────────┐    ┌──────────────────────┐ │  │
│  │  │   Detector   │───▶│ DetectedInteraction  │ │  │
│  │  │   .detect()  │    │      (list)          │ │  │
│  │  └──────────────┘    └──────────────────────┘ │  │
│  │                                ↓              │  │
│  │                      ┌──────────────────────┐ │  │
│  │                      │   Scorer.score()     │ │  │
│  │                      │   (occupancy calc)   │ │  │
│  │                      └──────────────────────┘ │  │
│  └────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │ContactResult│
                    │             │
                    │ • filter()  │
                    │ • to_df()   │
                    └─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  DataFrame  │
                    │  (ML-ready) │
                    └─────────────┘
```

---

## File Structure

```
kinship/contacts/
├── __init__.py              # Public API exports
├── contact_analyzer.py      # Main analyzer & result classes
├── interaction_types.py     # InteractionType enum
├── scorers.py               # Binary & Sigmoid scorers
├── serialization.py         # Save/Load (JSON, Pickle, HDF5)
├── geometry_utils.py        # Vector angle calculations
├── hydrogen_utils.py        # Distance-based H detection
└── detectors/
    ├── __init__.py          # Detector exports
    ├── base.py              # InteractionDetector ABC
    ├── salt_bridge.py       # Salt bridge detection
    ├── hbond.py             # Hydrogen bond detection
    ├── hydrophobic.py       # Hydrophobic contact detection
    ├── pi_pi.py             # Pi-pi stacking detection
    ├── cation_pi.py         # Cation-pi detection
    └── vdw.py               # Van der Waals detection
```

---

## Usage Examples

### Basic Analysis
```python
from kinship.contacts import ContactAnalyzer, InteractionType

# Create analyzer
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze structure
result = analyzer.analyze("protein.pdb")

# Get summary
print(f"Found {result.n_interactions} interactions")
```

### Filter by Type
```python
# Get only hydrogen bonds
hbonds = result.filter_by_type([InteractionType.HBOND])
print(f"Found {hbonds.n_interactions} H-bonds")
```

### Export for Machine Learning
```python
# Convert to pandas DataFrame
df = result.to_dataframe()

# Use in ML pipeline
X = df[["distance", "occupancy"]]
```

### Trajectory Analysis
```python
# Analyze MD trajectory
result = analyzer.analyze_trajectory(
    topology="protein.pdb",
    trajectory="trajectory.dcd",
    step=10  # Every 10th frame
)

# Filter by occupancy (fraction of frames)
persistent = result.filter_by_occupancy(min_occupancy=0.5)
```

### Save and Load (HPC Workflow)
```python
# Save results after analysis (on HPC cluster)
result = analyzer.analyze_trajectory("protein.pdb", "traj.dcd")
result.save("contacts.h5")  # HDF5: compressed, efficient

# Load results later (on local machine)
from kinship.contacts import ContactResult, load

result = ContactResult.load("contacts.h5")
# or
result = load("contacts.h5")

# Continue analysis
df = result.to_dataframe()
```

---

## Serialization (HPC Support)

For computationally expensive trajectory analyses, KINSHIP supports saving and loading results:

### Supported Formats

| Format | Extension | Best For | Features |
|--------|-----------|----------|----------|
| **JSON** | `.json` | Sharing, debugging | Human-readable, portable |
| **Pickle** | `.pkl`, `.pickle` | Speed | Fastest, Python-native |
| **HDF5** | `.h5`, `.hdf5` | Large trajectories | Compressed, efficient |

### API

```python
# Instance methods
result.save("file.h5")
loaded = ContactResult.load("file.h5")

# Module-level functions
from kinship.contacts import save, load
save(result, "file.h5")
loaded = load("file.h5")

# Explicit format (ignores extension)
result.save("file.dat", format="hdf5")
```

### Version Compatibility

All saved files include version information for forward compatibility:
- Files from older versions trigger a warning but still load
- Metadata (scoring type, source file, etc.) is preserved

---

## Comparison: KINSHIP vs KIN vs KIF

| Feature | KIN | KIF | KINSHIP |
|---------|-----|-----|---------|
| Scoring | Binary | Sigmoid | Both |
| Interaction Types | 6 | 4 | 6 |
| API Style | Functional | Functional | Object-Oriented |
| Trajectory Support | ✓ | ✓ | ✓ |
| DataFrame Export | Manual | ✓ | ✓ |
| ML Integration | Manual | ✓ | ✓ |
| Unified Interface | ✗ | ✗ | ✓ |
| Serialization | ✗ | ✗ | ✓ (JSON/Pickle/HDF5) |
| HPC Workflow | ✗ | ✗ | ✓ |
