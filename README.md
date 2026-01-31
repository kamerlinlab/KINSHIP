# KINSHIP - Unified Protein Interaction Network Analysis

KINSHIP is a unified Python package that combines the capabilities of [KIN (Key Interaction Networks)](https://github.com/kamerlinlab/KIN) and [KIF (Key Interactions Finder)](https://github.com/kamerlinlab/KIF) in an object-oriented framework for analyzing protein interaction networks.

## Overview

KINSHIP provides a class-based system for analyzing non-covalent interaction networks in proteins with two complementary approaches:

- **KIN Analysis**: Identify evolutionarily conserved interactions across protein families
- **KIF Analysis**: Identify key interactions that regulate conformational changes
- **Combined Analysis**: Use both approaches to find interactions that are both conserved and functionally important

## Key Features

✨ **Object-Oriented Design**: Clean class hierarchy with `InteractionNetwork` base class and specialized `KINNetwork` and `KIFNetwork` subclasses

🔧 **Flexible Usage**: Choose to use KIN capabilities, KIF capabilities, or both through the unified `KINSHIPNetwork` interface

📊 **Comprehensive Analysis**:
- Conserved interaction detection across protein families (KIN)
- Statistical importance scoring for conformational changes (KIF)
- Network similarity matrices and clustering
- Per-residue importance calculations

🎨 **Visualization Support**: Generate PyMOL and ChimeraX scripts to visualize results on 3D structures

## Installation

### Requirements
- Python 3.10 or higher
- NumPy, Pandas, SciPy, Matplotlib, NetworkX

### Install from source

```bash
git clone https://github.com/DYehorova/KINSHIP.git
cd KINSHIP
pip install -e .
```

### Install with pip (when published)

```bash
pip install kinship
```

## Quick Start

### Example 1: KIN Analysis (Conserved Networks)

```python
from kinship import KINSHIPNetwork, Interaction

# Create network for KIN analysis
network = KINSHIPNetwork(name="MyProtein", use_kin=True, use_kif=False)

# Add structures from protein family
structure1_interactions = [
    Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
    Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
]
network.add_structure("1ABC", structure1_interactions)

# Find conserved interactions
conserved = network.find_conserved_interactions(min_conservation=0.7)

# Find missing interactions in a target structure
missing = network.find_missing_interactions("1ABC")

# Generate visualization
network.visualize("output.py", format="pymol")
```

### Example 2: KIF Analysis (Conformational Changes)

```python
from kinship import KINSHIPNetwork, Interaction

# Create network for KIF analysis
network = KINSHIPNetwork(name="MyProtein", use_kin=False, use_kif=True)

# Set target type (continuous or categorical)
network.set_target_type("categorical")

# Add frame-by-frame interactions with target values
for frame_idx, state in enumerate(trajectory_states):
    frame_interactions = get_interactions_for_frame(frame_idx)
    network.add_frame_interactions(frame_interactions, state)

# Calculate importance scores
importance = network.calculate_importance_scores()

# Get top interactions
top_interactions = network.get_top_interactions(n=10)

# Calculate per-residue importance
residue_importance = network.calculate_residue_importance()

# Generate visualization
network.visualize("output.py", format="pymol")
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

KINSHIP uses a hierarchical object-oriented design:

```
InteractionNetwork (Abstract Base Class)
├── KINNetwork (Conserved network analysis)
├── KIFNetwork (Conformational change analysis)
└── KINSHIPNetwork (Unified interface)
```

### Core Classes

- **`Interaction`**: Represents a non-covalent interaction between two residues
- **`InteractionNetwork`**: Abstract base class with common functionality
- **`KINNetwork`**: Specialized class for conserved interaction analysis
- **`KIFNetwork`**: Specialized class for conformational change analysis
- **`KINSHIPNetwork`**: Unified class that combines KIN and KIF capabilities

## Documentation

### Class Reference

#### Interaction

```python
@dataclass
class Interaction:
    residue1: str          # Format: "ResName-ResNum-Chain"
    residue2: str          # Format: "ResName-ResNum-Chain"
    interaction_type: str  # e.g., "hydrogen_bond", "salt_bridge"
    distance: float        # Distance in Angstroms
    frequency: float       # Frequency (0-1)
    energy: Optional[float]
    metadata: Dict[str, Any]
```

#### KINSHIPNetwork

Main methods:

**KIN-specific methods:**
- `add_structure(structure_id, interactions)`: Add structure for KIN analysis
- `find_conserved_interactions(min_conservation)`: Find conserved interactions
- `find_missing_interactions(target_structure)`: Find missing interactions
- `get_similarity_matrix()`: Calculate structure similarity matrix

**KIF-specific methods:**
- `add_frame_interactions(interactions, target_value)`: Add trajectory frame
- `set_target_type(target_type)`: Set "continuous" or "categorical"
- `calculate_importance_scores(method)`: Calculate interaction importance
- `calculate_residue_importance()`: Calculate per-residue importance
- `get_top_interactions(n)`: Get top N important interactions

**Common methods:**
- `analyze()`: Perform complete analysis
- `visualize(output_path, analysis_type, format)`: Generate visualization scripts

## Examples

See the `examples/` directory for complete working examples:

- `example_kin_usage.py`: KIN analysis workflow
- `example_kif_usage.py`: KIF analysis workflow
- `example_combined_usage.py`: Combined KIN + KIF workflow

Run an example:

```bash
cd examples
python example_combined_usage.py
```

## Comparison with Original Packages

### vs. KIN
- **KINSHIP**: Object-oriented class system, integrated with KIF
- **Original KIN**: Functional approach, standalone package

### vs. KIF
- **KINSHIP**: Object-oriented class system, integrated with KIN
- **Original KIF**: Functional approach, standalone package

### Advantages of KINSHIP
1. Unified interface for both analysis types
2. Object-oriented design for easier extension
3. Ability to combine KIN and KIF analyses
4. Cleaner API with reusable components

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