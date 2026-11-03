# Contributing to KINSHIP

Thank you for your interest in contributing to KINSHIP! This document provides guidelines and instructions for contributing.

## Getting Started

### Development Setup

1. **Fork and clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/KINSHIP.git
cd KINSHIP
```

2. **Create a conda environment**

```bash
conda create -n kinship-dev python=3.10
conda activate kinship-dev
conda install -c conda-forge mdanalysis
```

3. **Install in development mode**

```bash
pip install -e ".[dev]"
```

4. **Install pre-commit hooks**

```bash
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=kinship --cov-report=html

# Run specific test file
pytest tests/test_contact_analyzer.py

# Run with verbose output
pytest -v
```

## Code Style

### Formatting

We use `ruff` for formatting and linting:

```bash
# Format code
ruff format .

# Check linting
ruff check .

# Fix auto-fixable issues
ruff check --fix .
```

### Type Hints

Use type hints for all public functions:

```python
def analyze(
    self,
    pdb_path: str,
    selection: Optional[str] = None,
    fast: bool = True,
) -> ContactResult:
    """
    Analyze contacts in a structure.
    
    Args:
        pdb_path: Path to PDB file.
        selection: MDAnalysis selection string.
        fast: Use fast detection mode.
    
    Returns:
        ContactResult with detected interactions.
    """
    ...
```

### Docstrings

Use Google-style docstrings:

```python
def calculate_distance(
    atom1: Atom,
    atom2: Atom,
) -> float:
    """
    Calculate distance between two atoms.
    
    Args:
        atom1: First atom.
        atom2: Second atom.
    
    Returns:
        Distance in Angstroms.
    
    Raises:
        ValueError: If atoms are from different universes.
    
    Example:
        >>> dist = calculate_distance(atom1, atom2)
        >>> print(f"Distance: {dist:.2f} Å")
    """
    ...
```

## Project Structure

```
AP-Net/          # AP-Net models and inference code used by kinship.ligand
docs/            # MkDocs sources (mkdocs.yml at the root)
examples/        # Example scripts and the usage guide
tests/           # pytest suite; tests/baseline/ holds recorded outputs
kinship/         # The package (below)
```

```
kinship/
├── contacts/                      # Contact detection
│   ├── contact_analyzer.py        # ContactAnalyzer: entry point for structures and trajectories
│   ├── contact_result.py          # ContactResult: contacts and per-frame scores
│   ├── interaction_types.py       # InteractionType
│   ├── scorers.py                 # BinaryScorer, SigmoidScorer
│   ├── options.py                 # Shared analyze() defaults and option checks
│   ├── constants.py               # Shared constants for contact analysis
│   ├── geometry_utils.py          # Geometry helpers
│   ├── hydrogen_utils.py          # Hydrogen handling
│   ├── network_convert.py         # ContactResult to KIN, KIF, and WatCon networks
│   ├── legacy_loaders.py          # Read KIN and KIF contact files
│   ├── serialization.py           # JSON, pickle, and HDF5 save and load
│   ├── detectors/                 # Detailed path: one detector per interaction type
│   │   ├── base.py                # InteractionDetector base class
│   │   ├── salt_bridge.py
│   │   ├── hbond.py
│   │   ├── hydrophobic.py
│   │   ├── pi_pi.py
│   │   ├── cation_pi.py
│   │   ├── vdw.py
│   │   ├── base_pair.py           # Nucleic-acid base pairing
│   │   └── base_stacking.py       # Nucleobase stacking
│   └── fast/                      # Fast vectorized trajectory path (fast=True)
│       ├── trajectory.py          # Orchestration
│       ├── config.py              # Settings for one run
│       ├── pairs.py               # Residue-pair scores from a neighbor search
│       ├── scoring.py             # Score one residue pair
│       ├── classification.py      # Contact type classification
│       ├── hbonds.py              # Hydrogen-bond indexing
│       ├── frame_geometry.py      # Per-frame residue indexing and geometric checks
│       ├── hits.py                # Running totals in memory, per-frame hits on disk
│       ├── active_region.py       # Active-region limit and water cap
│       ├── water.py               # Water contact IDs and density-site remapping
│       ├── parallel.py            # Process pool
│       └── result_builder.py      # Build trajectory ContactResult objects
│
├── analysis/                      # Statistical analysis
│   ├── base_analyzer.py           # BaseScoringAnalyzer
│   ├── regression.py              # RegressionAnalyzer
│   ├── classification.py          # ClassificationAnalyzer
│   ├── collective_variables.py    # RMSD, distance, angle, dihedral, radius of gyration
│   └── conservation/              # Conservation strategies
│       ├── base.py                # Shared result types
│       └── strategies.py          # Identity, sequence, structural, and spatial conservation
│
├── kin/                           # Conserved contacts across structures
│   ├── kin_network.py             # KINNetwork, SharedContact
│   └── _msa_subtract.py           # MSA-aware subtraction
│
├── kif/                           # Contact importance along a trajectory
│   └── kif_network.py             # KIFNetwork
│
├── watcon/                        # Water networks
│   ├── watcon_network.py          # WatConNetwork
│   ├── models.py                  # WaterSite and other result models
│   ├── coordinates.py             # Water oxygens, site assignment, site PDBs
│   ├── density.py                 # Water sites from a density grid
│   ├── watcon_clustering.py       # HDBSCAN, DBSCAN, or OPTICS clustering
│   ├── conservation.py            # Conserved water sites across structures
│   ├── geometry.py                # Angle-based water interaction classes
│   └── analysis.py                # Numerical analysis of water networks
│
├── protein_path/                  # Paths to a functional site
│   ├── protein_path_network.py    # ProteinPathNetwork
│   ├── topology.py                # Residue nodes and covalent/peptide neighbors
│   ├── contacts.py                # Contact filtering for path graphs
│   ├── graph.py                   # Residue graph assembly
│   ├── correlation.py             # Residue motion coupling
│   ├── communication.py           # Source-to-sink betweenness
│   ├── shortest_paths.py          # Shortest paths
│   ├── ranking.py                 # Node roles and centrality
│   └── constants.py               # Shared constants
│
├── ligand/                        # Protein-ligand SAPT0 energies
│   ├── ligand_analyzer.py         # LigandInteractionAnalyzer, LigandInteractionResult
│   ├── apnet_predictor.py         # APNetPredictor: AP-Net SAPT0 predictions
│   └── interaction_classifier.py  # InteractionClassifier: contact types from SAPT0 terms
│
├── alignment/                     # Sequence and structure alignment
│   ├── msa.py                     # MSAAligner, MultipleSequenceAlignment
│   ├── residue_mapping.py         # ResidueMapper
│   ├── structural.py              # StructuralAligner
│   └── sequence_utils.py          # Sequence helpers
│
├── visualization/                 # Output
│   ├── pymol_export.py            # PyMOL script writers
│   └── network_operations.py      # Set operations, NetworkOperationResult
│
├── preparation/                   # Input preparation
│   ├── pipeline.py                # PreparationPipeline
│   ├── models.py                  # InputSource, InputCollection
│   ├── prep_topology.py           # Chain IDs and prepped PDB/PQR files
│   └── mapping/
│       └── strategies.py          # Mapping strategies for conservation
│
├── chemistry/
│   └── registry.py                # Residue names and chemistry registry
│
├── scoring/
│   └── base.py                    # Scoring protocols and presets
│
├── core/                          # Network base classes
│   ├── interaction_network.py     # InteractionNetwork
│   ├── kinship_network.py         # KINSHIPNetwork: base of the KIN, KIF, WatCon, and path networks
│   ├── interaction.py             # Interaction, InteractionKey
│   ├── endpoints.py               # Endpoint, MoleculeKind
│   └── progress.py                # Progress messages
│
└── utils/                         # Empty
```

Each package's `__init__.py` exports its public names, so users import from the package (for example `from kinship.contacts import ContactAnalyzer`). Add a new public class to that `__init__.py` and to the table in the README's Architecture section.

## Contributing Guidelines

### Reporting Bugs

1. Check existing issues to avoid duplicates
2. Use the bug report template
3. Include:
   - KINSHIP version
   - Python version
   - Operating system
   - Minimal reproducible example
   - Expected vs actual behavior

### Suggesting Features

1. Check existing issues/discussions
2. Use the feature request template
3. Describe the use case
4. Provide examples of desired API

### Pull Requests

1. **Create a branch**

```bash
git checkout -b feature/my-new-feature
```

2. **Make changes**
   - Follow code style guidelines
   - Add tests for new functionality
   - Update documentation

3. **Test your changes**

```bash
pytest
ruff check .
```

4. **Commit with clear messages**

```bash
git commit -m "Add feature: describe what it does"
```

5. **Push and create PR**

```bash
git push origin feature/my-new-feature
```

6. **PR checklist**
   - [ ] Tests pass
   - [ ] Code is formatted
   - [ ] Documentation updated
   - [ ] Changelog updated (if applicable)

## Adding New Interaction Types

To add a new interaction detector:

1. **Create detector class**

```python
# kinship/contacts/detectors/my_detector.py
from kinship.contacts.detectors.base import InteractionDetector
from kinship.contacts.interaction_types import InteractionType

class MyDetector(InteractionDetector):
    """Detect my custom interaction type."""
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.MY_TYPE
    
    def detect(self, universe) -> List[DetectedInteraction]:
        # Implementation
        pass
```

2. **Register in detectors/__init__.py**

3. **Add to InteractionType enum** (if new type)

4. **Add tests**

5. **Update documentation**

## Documentation

### Building Docs Locally

```bash
# Install docs dependencies
pip install mkdocs mkdocs-material mkdocstrings mkdocstrings-python

# Build and serve
mkdocs serve

# Open http://localhost:8000
```

### Writing Documentation

- Use clear, concise language
- Include code examples
- Add cross-references to related sections
- Use admonitions for notes/warnings

```markdown
!!! note "Important"
    This is an important note.

!!! warning
    Be careful with this setting.
```

## Questions?

- Open a GitHub Discussion for questions
- Check existing documentation
- Review closed issues

Thank you for contributing!
