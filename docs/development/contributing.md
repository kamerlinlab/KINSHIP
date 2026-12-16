# Contributing to KINSHIP

## Development setup

1. Clone the repository.

```bash
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP
```

2. Create a conda environment with MDAnalysis and MUSCLE.

```bash
conda create -n kinship python=3.10
conda activate kinship
conda install -c conda-forge mdanalysis
conda install -c bioconda muscle
```

3. Install KINSHIP in editable mode with the development tools (pytest,
   pytest-cov, black, flake8).

```bash
pip install -e ".[dev]"
```

Optional extras: `h5py` for `.h5` results, `MDAnalysisTests` for the
trajectory and baseline tests, and TensorFlow for AP-Net ligand energies.

## Running tests

```bash
pytest                                   # every test in tests/
pytest tests/test_contacts.py            # one file
pytest -k "fast and water"               # tests whose names match
pytest --cov=kinship --cov-report=html   # with coverage
```

Some tests skip when an optional dependency is missing: MUSCLE for
`test_alignment.py`, `MDAnalysisTests` for `test_collective_variables.py` and
`test_baseline_equivalence.py`, and `h5py` for the HDF5 tests in
`test_serialization.py`. Run `pytest -rs` to see why each test skipped.

### Baseline equivalence

`tests/test_baseline_equivalence.py` runs every analysis mode in
`tests/baseline/modes.py` (fast and detailed, binary and sigmoid, individual
and clustered waters, active regions, a single frame) and compares the
contacts, distances, and scores with the recorded `tests/baseline/*.npz`
files. A refactor must keep this test passing.

When a change is meant to alter results, record new baselines on the new
code, check the differences, and commit the `.npz` files with the change:

```bash
python tests/baseline/record_baseline.py                 # every mode
python tests/baseline/record_baseline.py fast_protein_sigmoid   # one mode
```

## Code style

- Match the surrounding code: its naming, comment density, and idiom.
- Use type hints on public functions and Google-style docstrings (the API
  pages are generated from them; see [Documentation](#documentation)).
- One implementation per job. Before 1.0, a changed API is changed
  everywhere, with no compatibility shims.
- Respect the package layers in [Architecture](architecture.md#package-layers):
  a lower layer never imports a higher one at module level.
- Constants users may tune go in `kinship/core/constants.py`; default water
  names are `DEFAULT_WATER_NAMES` in `kinship/core/endpoints.py`.

```python
import numpy as np
from MDAnalysis import Universe


def extract_distance(
    universe: Universe,
    selection1: str,
    selection2: str,
) -> np.ndarray:
    """Distance between the centers of mass of two selections on every frame.

    Args:
        universe: Universe with the trajectory loaded.
        selection1: MDAnalysis selection for the first group.
        selection2: MDAnalysis selection for the second group.

    Returns:
        One distance in Å per frame.
    """
```

## Project structure

```
AP-Net/          # AP-Net models and inference code used by kinship.ligand
docs/            # MkDocs sources (mkdocs.yml at the root)
examples/        # comprehensive_usage_guide.md: a single-file guide for readers without the site
kin_kif_examples/ # KIN and KIF output files read by the legacy-loader tests
tests/           # pytest suite; tests/baseline/ holds recorded outputs
kinship/         # The package (below)
```

```
kinship/
├── contacts/                      # Contact detection
│   ├── contact_analyzer.py        # ContactAnalyzer: entry point for structures and trajectories
│   ├── options.py                 # AnalysisOptions: every analyze() option and its default
│   ├── selections.py              # Which molecules an analysis includes
│   ├── trajectory_run.py          # Shared by the fast and detailed trajectory paths
│   ├── scorers.py                 # BinaryScorer, SigmoidScorer
│   ├── geometry_utils.py          # Geometry helpers
│   ├── hydrogen_utils.py          # Hydrogen handling
│   ├── legacy_loaders.py          # Read KIN and KIF contact files
│   ├── detectors/                 # Detailed path: one detector per interaction type
│   │   ├── base.py                # InteractionDetector base class and residue helpers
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
│       ├── config.py              # FastConfig: the options plus per-run values, for workers
│       ├── pairs.py               # Residue-pair scores from a neighbor search
│       ├── classification.py      # Contact type classification
│       ├── hbonds.py              # Hydrogen-bond indexing
│       ├── frame_geometry.py      # Per-frame residue indexing and geometric checks
│       ├── hits.py                # Running totals in memory, per-frame hits on disk
│       ├── active_region.py       # Active-region water limit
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
│       └── strategies.py          # IdentityConservation, SpatialSiteConservation
│
├── kin/                           # Conserved contacts across structures
│   ├── kin_network.py             # KINNetwork, SharedContact
│   ├── _msa_positions.py          # MSA positions of contact endpoints, ligands included
│   └── _msa_subtract.py           # MSA-aware subtraction
│
├── kif/                           # Contact importance along a trajectory
│   └── kif_network.py             # KIFNetwork
│
├── water/                         # Water sites, shared by contacts and WatCon
│   ├── models.py                  # WaterSite, WaterSiteResult
│   ├── coordinates.py             # Water oxygens, site assignment, site PDBs
│   ├── clustering.py              # HDBSCAN, DBSCAN, or OPTICS clustering
│   ├── density.py                 # Water sites from a density grid
│   └── limits.py                  # Water-count guard and trajectory water box
│
├── watcon/                        # Water networks
│   ├── watcon_network.py          # WatConNetwork
│   ├── models.py                  # WaterAnalysisSummary, WaterCommonalityResult
│   ├── ligand_atoms.py            # Ligand atoms behind ligand–water contacts, for PyMOL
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
│   ├── structure_alignment.py     # align_structures: CE structural alignment
│   ├── superposition.py           # superpose, fit, Superposition
│   └── sequence_utils.py          # Sequence helpers
│
├── visualization/                 # Output
│   ├── pymol_export.py            # PyMOL script writers
│   └── network_operations.py      # Set operations, NetworkOperationResult
│
├── preparation/
│   └── prep_topology.py           # Chain IDs and prepped PDB/PQR files
│
├── chemistry/
│   ├── registry.py                # Residue names and chemistry registry
│   ├── residue_spec.py            # Residue chemistry specs
│   ├── custom_residues.py         # Custom protein residues: the one file to edit to add one
│   └── ligand.py                  # Ligand atom roles (perceive_ligand)
│
└── core/                          # Shared data model
    ├── endpoints.py               # Endpoint, MoleculeKind
    ├── interaction.py             # Interaction, InteractionKey
    ├── interaction_types.py       # InteractionType
    ├── constants.py               # Shared constants (water cap, score gates); edit these here
    ├── contact_result.py          # ContactResult: contacts and per-frame scores
    ├── serialization.py           # JSON, pickle, and HDF5 save and load
    ├── interaction_network.py     # InteractionNetwork: base of the KIN, KIF, WatCon, and path networks
    └── progress.py                # Progress messages
```

Each package's `__init__.py` exports its public names, so users import from
the package (for example `from kinship.analysis import RegressionAnalyzer`).
The most used classes are also exported from `kinship` itself. Add a new
public class to that `__init__.py` and to the table in the README's
Architecture section.

## Adding an interaction type

How contacts are detected is described in
[Contacts module architecture](contacts-module.md).

1. **Add the type** to `InteractionType` in
   `kinship/core/interaction_types.py`, with its aliases in `from_string`
   and its name in `to_string`.

2. **Write the detector** in `kinship/contacts/detectors/`:

```python
from typing import List, Optional

from MDAnalysis import Universe

from kinship.contacts.detectors.base import InteractionDetector
from kinship.core.endpoints import Endpoint
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType


class MyDetector(InteractionDetector):
    """Detect my interaction between two residues."""

    def __init__(self, cutoff: float = 4.0):
        self.cutoff = cutoff

    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.MY_TYPE

    @property
    def default_cutoff(self) -> float:
        return 4.0

    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        # Ligand and nucleic-acid roles; None for protein (use kinship.chemistry.registry)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        ...
        return [Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part="sc"),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part="sc"),
            InteractionType.MY_TYPE,
            distance=min_dist,
        )]
```

3. **Register it** in `ContactAnalyzer._init_detectors`, add it to
   `priority_order` in `ContactAnalyzer._detect_interactions`, and export it
   from `detectors/__init__.py`.

4. **Give it a PyMOL color** in `INTERACTION_COLORS` in
   `kinship/visualization/pymol_export.py`.

5. **Decide what the fast path does.** It labels contacts in
   `fast/classification.py:classify_fast_pair` and runs only the π–π and
   cation–π detectors per frame. Either add the type there, or document that
   it is detected only on single frames and with `fast=False`.

6. **Add tests**, and record new baselines if existing results change.

7. **Update the documentation**: `docs/concepts/interaction-types.md` and
   `docs/development/contacts-module.md`.

## Pull requests

1. Branch from `main`:

```bash
git checkout -b IMPROV_short_description
```

2. Make the change, with tests and documentation.
3. Run `pytest` and, if you changed docs, `mkdocs build --strict`.
4. Push and open a pull request against `main`.

Checklist:

- [ ] Tests pass, including `test_baseline_equivalence.py`
- [ ] New behavior has tests
- [ ] README and `docs/` updated
- [ ] `mkdocs build --strict` passes

## Reporting bugs

Open a GitHub issue with the KINSHIP version, Python version, operating
system, a minimal example that reproduces the problem, and the expected and
actual behavior.

## Documentation

The site is built with MkDocs and the Material theme from `docs/` and
`mkdocs.yml`. API pages use mkdocstrings (`::: kinship.module.Class`) to
render docstrings.

```bash
pip install mkdocs mkdocs-material "mkdocstrings[python]"
mkdocs serve            # live preview at http://127.0.0.1:8000
mkdocs build --strict   # fail on broken links and missing pages
```

- Add a new page to `nav` in `mkdocs.yml`.
- The README is a short overview with one example per analysis; detail
  belongs on the site. Keep the README examples and the
  [Quick start](../getting-started/quickstart.md) in step.
- Every Python block must run. Use the placeholder file names the existing
  pages use (`complex.pdb`, `protein.prmtop`, `trajectory.dcd`,
  `structures/*.pdb`), and show real output, not invented numbers.
- Don't repeat input preparation on each page; link to
  [Preparing your system](../getting-started/preparing-inputs.md).
- Use admonitions for notes and warnings:

```markdown
!!! warning
    Fix periodic boundaries before analysis.
```
