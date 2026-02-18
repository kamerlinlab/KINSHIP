# Architecture

This document describes the internal architecture of KINSHIP.

## Module Overview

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
├── analysis/              # Statistical analysis (KIF-style)
│   ├── RegressionAnalyzer # Correlation with continuous CVs
│   ├── ClassificationAnalyzer # State discrimination (JS distance)
│   └── collective_variables # CV extraction utilities
│
├── kin/                   # KIN-specific analysis
│   ├── SharedNetworkAnalyzer # MSA-based conservation analysis
│   └── SharedNetworkResult   # Results with MSA mapping
│
├── alignment/             # Sequence alignment
│   ├── MSAAligner         # MUSCLE interface
│   ├── ResidueMapper      # PDB↔MSA position mapping
│   └── sequence_utils     # Sequence utilities
│
├── ligand/                # Protein-ligand analysis
│   ├── LigandInteractionAnalyzer # Main analyzer
│   ├── APNetPredictor     # SAPT0 energy predictions
│   └── InteractionClassifier # Type classification
│
├── visualization/         # Output generation
│   ├── pymol_export       # PyMOL script generation
│   └── network_operations # Set operations on networks
│
└── core/                  # Core data structures
    ├── InteractionNetwork # Concrete base class for networks
    ├── KINSHIPNetwork     # Extended network with scoring/visualization
    ├── KINNetwork         # Conservation analysis (inherits KINSHIPNetwork)
    └── KIFNetwork         # Trajectory analysis (inherits KINSHIPNetwork)
```

## Class Hierarchy

```
InteractionNetwork (concrete base)
    │   • Basic interaction storage
    │   • add_interaction(), get_interactions()
    │   • to_dataframe(), analyze()
    │   • to_networkx()
    │
    └── KINSHIPNetwork
            │   • Score tracking (binary/continuous)
            │   • visualize() - PyMOL/ChimeraX output
            │   • compare_to(), merge_with()
            │
            ├── KINNetwork
            │       • Conservation analysis across structures
            │       • add_structure()
            │       • find_conserved_interactions()
            │       • get_similarity_matrix()
            │
            └── KIFNetwork
                    • Importance analysis across trajectory frames
                    • add_frame_interactions()
                    • calculate_importance_scores()
                    • get_top_interactions()
```

## Data Flow

```
                    ┌─────────────────┐
                    │   Input Files   │
                    │  PDB/Topology   │
                    │   Trajectory    │
                    └────────┬────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │      ContactAnalyzer         │
              │  ─────────────────────────── │
              │  • analyze() - structure/traj│
              └──────────────┬───────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │       ContactResult          │
              │  ─────────────────────────── │
              │  • interactions: List        │
              │  • scores: DataFrame (traj)  │
              │  • filter_by_type/occupancy  │
              └──────────────┬───────────────┘
                             │
           ┌─────────────────┼─────────────────┐
           │                 │                 │
           ▼                 ▼                 ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ SharedNetwork    │ │ Regression       │ │ Classification   │
│ Analyzer (KIN)   │ │ Analyzer (KIF)   │ │ Analyzer (KIF)   │
│ ──────────────── │ │ ──────────────── │ │ ──────────────── │
│ MSA alignment    │ │ Pearson corr.    │ │ JS distance      │
│ Conservation     │ │ Mutual info      │ │ Mutual info      │
│ metrics          │ │ with CV          │ │ between states   │
└────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ SharedNetwork    │ │ Top correlated   │ │ State-discrim.   │
│ Result           │ │ interactions     │ │ interactions     │
│ ──────────────── │ └──────────────────┘ └──────────────────┘
│ Conserved/Unique │
│ networks         │
└──────────────────┘
```

## Contact Analysis Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              ContactAnalyzer                                     │
│  ┌───────────────────────────────────────────────────────────────────────────┐  │
│  │  Main entry point for contact analysis                                     │  │
│  │                                                                            │  │
│  │  • analyze(topology, trajectory=None) → ContactResult                      │  │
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
│  └────────────────────────────┘                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Detector Hierarchy

```
┌─────────────────────────────────────────────────────────────────┐
│           InteractionDetector (ABC)                              │
│  ───────────────────────────────────────────────────────────────│
│  Abstract base class defining detector interface                 │
│                                                                  │
│  • interaction_type: InteractionType (abstract property)         │
│  • detect(universe) → List[DetectedInteraction] (abstract)       │
│  • _get_residue_name(universe, res_num) → str (helper)          │
└─────────────────────────────────────────────────────────────────┘
                                │
                    Inheritance │
        ┌───────────┬───────────┼───────────┬───────────┬───────────┐
        ▼           ▼           ▼           ▼           ▼           ▼
   ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
   │  Salt   │ │ H-bond  │ │ Hydro-  │ │  Pi-Pi  │ │ Cation- │ │   VDW   │
   │ Bridge  │ │Detector │ │ phobic  │ │Detector │ │   Pi    │ │Detector │
   │Detector │ │         │ │Detector │ │         │ │Detector │ │         │
   └─────────┘ └─────────┘ └─────────┘ └─────────┘ └─────────┘ └─────────┘
```

## Analysis Module Architecture

### Regression Analysis (KIF)

For correlating contacts with continuous collective variables:

```
┌────────────────────────────────────────────────────────┐
│                 RegressionAnalyzer                     │
│  ────────────────────────────────────────────────────  │
│  INPUT:                                                │
│    • ContactResult (with scores DataFrame)             │
│    • target_values: np.ndarray (CV per frame)          │
│                                                        │
│  METHODS:                                              │
│    • calc_linear_correlation() → Dict[str, float]      │
│    • calc_mutual_information() → Dict[str, float]      │
│    • get_top_interactions(n, method) → List            │
│                                                        │
│  OUTPUT:                                               │
│    • Ranked interactions by correlation/MI             │
└────────────────────────────────────────────────────────┘
```

### Classification Analysis (KIF)

For discriminating between conformational states:

```
┌────────────────────────────────────────────────────────┐
│              ClassificationAnalyzer                    │
│  ────────────────────────────────────────────────────  │
│  INPUT:                                                │
│    • results: Dict[class_name, ContactResult]          │
│    • class_names: List[str] (exactly 2 classes)        │
│                                                        │
│  METHODS:                                              │
│    • calc_js_distances() → Dict[str, float]            │
│    • calc_mutual_information() → Dict[str, float]      │
│    • get_top_interactions(n, method) → List            │
│    • get_class_statistics(feature) → Dict              │
│                                                        │
│  OUTPUT:                                               │
│    • Ranked interactions by JS distance/MI             │
│    • Per-class occupancy and statistics                │
└────────────────────────────────────────────────────────┘
```

## KIN Module Architecture

### Shared Network Analysis

```
┌────────────────────────────────────────────────────────┐
│              SharedNetworkAnalyzer                     │
│  ────────────────────────────────────────────────────  │
│  INPUT:                                                │
│    • pdb_files: List[Path]                             │
│    • min_structures: int                               │
│                                                        │
│  PROCESS:                                              │
│    1. Extract contacts from each structure             │
│    2. Perform MSA alignment (MUSCLE)                   │
│    3. Map contacts to MSA positions                    │
│    4. Find shared contacts                             │
│                                                        │
│  OUTPUT:                                               │
│    • SharedNetworkResult                               │
└────────────────────────────────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│                SharedNetworkResult                     │
│  ────────────────────────────────────────────────────  │
│  CONTENTS:                                             │
│    • msa: MultipleSequenceAlignment                    │
│    • all_contacts: Dict[str, ContactResult]            │
│    • shared_contacts: List[SharedContact]              │
│                                                        │
│  METHODS:                                              │
│    • get_highly_conserved(min_fraction)                │
│    • project_to_structure(name) → PDB coords           │
│    • to_pymol(structure, mode="conserved"|"full")      │
│    • to_dataframe()                                    │
└────────────────────────────────────────────────────────┘
```

## Network Operations

Set-like operations on contact networks:

```
┌─────────────────────────────────────────────────────────┐
│                Network Operations                       │
│  ─────────────────────────────────────────────────────  │
│                                                         │
│  subtract_networks(A, B) → A - B                        │
│    Contacts in A but not in B (unique to A)             │
│                                                         │
│  add_networks(A, B, ...) → A ∪ B ∪ ...                  │
│    All contacts from any network (union)                │
│                                                         │
│  intersect_networks(A, B, ...) → A ∩ B ∩ ...           │
│    Contacts common to all networks                      │
│                                                         │
│  symmetric_difference(A, B) → (A - B) ∪ (B - A)         │
│    Contacts unique to either network                    │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

## Scoring Strategies

### Binary Scoring (KIN-style)

```python
# Contact is present (1.0) or absent (0.0)
score = 1.0 if distance < cutoff else 0.0
```

- Used for: Conservation analysis, presence/absence detection
- Output: Discrete (0 or 1)

### Sigmoid Scoring (KIF-style)

```python
# Continuous score based on distance
# 1.0 at optimal distance, decays with deviation
score = 1 / (1 + exp(k * (distance - cutoff)))
```

- Used for: Trajectory analysis, correlation studies
- Output: Continuous (0.0 to 1.0)

## Interaction Types

| Type | Description | Detection Criteria |
|------|-------------|-------------------|
| SALT_BRIDGE | Ionic interaction | Charged residues within 4.0Å |
| HBOND | Hydrogen bond | Donor-acceptor with H within 3.5Å, angle >120° |
| HYDROPHOBIC | Hydrophobic contact | Nonpolar residues within 4.5Å |
| PI_PI | π-π stacking | Aromatic rings within 5.5Å, proper orientation |
| CATION_PI | Cation-π interaction | Charged + aromatic within 6.0Å |
| VDW | van der Waals | Any atoms within 4.0Å (after other types) |

## Collective Variables

Built-in CV extractors for trajectory analysis:

```python
from kinship.analysis.collective_variables import (
    extract_rmsd,              # RMSD to reference
    extract_distance,          # Distance between selections
    extract_angle,             # Angle between 3 points
    extract_dihedral,          # Dihedral angle
    extract_radius_of_gyration, # Compactness
    extract_custom,            # User-defined function
    normalize_cv,              # Scale to [0,1] or z-score
)
```

## Serialization Formats

| Format | Use Case | Pros | Cons |
|--------|----------|------|------|
| JSON | Human-readable output | Easy to inspect | Large files |
| Pickle | Fast Python-only I/O | Fast, preserves objects | Not portable |
| HDF5 | Large trajectory data | Compressed, efficient | Requires h5py |

## Visualization Output

PyMOL scripts are generated with:

- Interaction-type specific coloring
- Optional edge weighting by score/conservation
- CGO objects for distance lines
- Residue selection helpers
