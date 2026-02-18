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
kinship/
├── contacts/           # Contact detection
│   ├── __init__.py
│   ├── contact_analyzer.py
│   ├── interaction_types.py
│   ├── scorers.py
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── salt_bridge.py
│   │   ├── hbond.py
│   │   └── ...
│   ├── serialization.py
│   └── legacy_loaders.py
│
├── analysis/           # Statistical analysis
│   ├── __init__.py
│   ├── regression.py
│   ├── classification.py
│   └── collective_variables.py
│
├── kin/               # KIN-specific
│   ├── __init__.py
│   └── shared_network.py
│
├── ligand/            # Ligand analysis
│   ├── __init__.py
│   ├── ligand_analyzer.py
│   ├── apnet_predictor.py
│   └── interaction_classifier.py
│
├── alignment/         # MSA utilities
│   ├── __init__.py
│   ├── msa.py
│   └── residue_mapping.py
│
├── visualization/     # Output generation
│   ├── __init__.py
│   └── pymol_export.py
│
└── core/             # Core utilities
    ├── __init__.py
    └── network.py
```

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
