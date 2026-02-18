# Installation

## Requirements

KINSHIP requires:

- **Python 3.10 or higher**
- MDAnalysis (trajectory handling)
- NumPy, Pandas (data manipulation)
- SciPy, scikit-learn (statistical analysis)
- NetworkX (graph operations)
- BioPython (structure parsing)

### Optional Dependencies

For ligand analysis with AP-Net:

- PyTorch
- AP-Net models

For visualization:

- PyMOL (for viewing generated scripts)
- ChimeraX (alternative visualization)

## Installation Methods

### Install from Source (Recommended)

```bash
# Clone the repository
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP

# Install in development mode
pip install -e .
```

### Install with Conda (Recommended for Dependencies)

```bash
# Create a new conda environment
conda create -n kinship python=3.10
conda activate kinship

# Install MDAnalysis (better with conda)
conda install -c conda-forge mdanalysis

# Clone and install KINSHIP
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP
pip install -e .
```

### Install with All Optional Dependencies

```bash
pip install -e ".[all]"
```

Or install specific extras:

```bash
# For ligand analysis
pip install -e ".[ligand]"

# For documentation building
pip install -e ".[docs]"

# For development
pip install -e ".[dev]"
```

## Verifying Installation

Test your installation:

```python
import kinship
print(f"KINSHIP version: {kinship.__version__}")

# Test contact analysis
from kinship.contacts import ContactAnalyzer
analyzer = ContactAnalyzer()
print("Contact analyzer ready!")

# Test if MDAnalysis is available
import MDAnalysis
print(f"MDAnalysis version: {MDAnalysis.__version__}")
```

## Setting Up AP-Net (Optional)

For protein-ligand analysis with AP-Net energy decomposition:

1. Download AP-Net models:

```bash
# Models are included in kinship/ligand/apnet_models/
# Or download separately from the AP-Net repository
```

2. Verify AP-Net setup:

```python
from kinship.ligand import LigandInteractionAnalyzer
from pathlib import Path

models_dir = Path("kinship/ligand/apnet_models")
analyzer = LigandInteractionAnalyzer(apnet_model_dir=models_dir)
print("AP-Net ready!")
```

## Troubleshooting

### MDAnalysis Installation Issues

If you have issues with MDAnalysis on macOS with M1/M2:

```bash
# Use conda-forge channel
conda install -c conda-forge mdanalysis
```

### Missing Hydrogen Atoms

For hydrogen bond detection, structures need hydrogen atoms:

```bash
# Add hydrogens with reduce (AmberTools)
reduce protein.pdb > protein_H.pdb

# Or use PyMOL
# h_add all
# save protein_H.pdb
```

### Memory Issues with Large Trajectories

For large trajectories, use frame striding:

```python
result = analyzer.analyze(
    "system.prmtop",
    "trajectory.dcd",
    stride=10  # Analyze every 10th frame
)
```

## Next Steps

- Follow the [Quick Start Guide](quickstart.md) to run your first analysis
- Learn about [Contact Analysis](../user-guide/contacts.md)
- Explore [Example Analyses](../examples/ptp-analysis.md)
