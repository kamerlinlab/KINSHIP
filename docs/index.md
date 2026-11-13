# KINSHIP - Unified Protein Interaction Network Analysis

<div align="center">
  <p><strong>Combining KIN and KIF for comprehensive protein interaction network analysis</strong></p>
</div>

---

KINSHIP is a unified Python package that combines the capabilities of [KIN (Key Interaction Networks)](https://github.com/kamerlinlab/KIN) and [KIF (Key Interactions Finder)](https://github.com/kamerlinlab/KIF) in an object-oriented framework for analyzing protein interaction networks.

## Overview

KINSHIP provides a comprehensive system for analyzing non-covalent interaction networks in proteins:

| Analysis Type | Description | Origin |
|--------------|-------------|--------|
| **Contact Analysis** | Detect 6 types of molecular interactions with binary or continuous scoring | Core |
| **Shared Network (KIN)** | Identify evolutionarily conserved interactions across protein families using MSA-based alignment | KIN |
| **Regression Analysis (KIF)** | Identify key interactions correlated with continuous collective variables | KIF |
| **Classification Analysis (KIF)** | Identify interactions that discriminate between conformational states | KIF |
| **Ligand Analysis** | Protein-ligand interactions with AP-Net SAPT0 energy decomposition | Extended |
| **Network Operations** | Set operations (union, intersection, difference) on contact networks | Extended |

## Key Features

### :material-molecule: Comprehensive Contact Detection

- **6 interaction types**: salt bridges, hydrogen bonds, hydrophobic, π-π stacking, cation-π, van der Waals
- **Binary scoring**: Presence/absence (KIN-style)
- **Sigmoid scoring**: Distance-based continuous (KIF-style)
- **Full trajectory support** with MDAnalysis

### :material-dna: KIN-style Conservation Analysis

- **MSA-based alignment**: MUSCLE integration for sequence alignment across homologs
- **Multi-structure comparison**: Analyze contacts across protein families
- **Conservation metrics**: Quantify interaction conservation (0-100%)
- **Network categories**:
    - **Conserved network**: Contacts present in all/most structures
    - **Shared contacts**: Contacts in ≥N structures
    - **Unique contacts**: Structure-specific interactions
    - **Missing contacts**: Contacts absent from specific structures

### :material-chart-line: KIF-style Statistical Analysis

#### Regression Analysis
Identify interactions correlated with conformational changes:

- **Linear (Pearson) correlation**: Between contact scores and collective variables
- **Mutual information**: Capture non-linear relationships
- **Built-in CV extraction**: RMSD, distances, angles, dihedrals, radius of gyration

#### Classification Analysis
Identify interactions that discriminate between conformational states:

- **Jensen-Shannon distance**: Measure distribution divergence between states
- **Mutual information**: Quantify state-discriminating power
- **Per-class statistics**: Mean, std, occupancy for each state

### :material-set-center: Network Operations

Perform set-like operations on contact networks:

- **Subtraction (A - B)**: Find contacts unique to network A
- **Union (A ∪ B)**: Combine all contacts from multiple networks
- **Intersection (A ∩ B)**: Find contacts common to all networks
- **Symmetric Difference**: Contacts unique to either network

### :material-flask: Ligand Interaction Analysis

- **AP-Net SAPT0 energy decomposition** for protein-ligand contacts
- **Energy components**: Electrostatic, exchange, induction, dispersion
- **Automatic classification**: Hydrogen bonds, π-stacking, hydrophobic, etc.
- **SAPT-based visualization**: Color contacts by dominant energy component

### :material-eye: Visualization

- **PyMOL script generation** with interaction-type coloring
- **Conservation-weighted edges** for shared network visualization
- **Customizable representations** for publication-ready figures

## Quick Example

```python
from kinship.contacts import ContactAnalyzer
from kinship.kin import KINNetwork
from kinship.analysis import ClassificationAnalyzer

# 1. Basic contact analysis
analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze("protein.pdb")
print(f"Detected {result.n_interactions} interactions")

# 2. Conservation analysis (KIN-style)
kin = KINNetwork.from_structures(["prot1.pdb", "prot2.pdb", "prot3.pdb"], chain="A")
conserved = kin.find_conserved_interactions(1.0, structure="prot1")
print(f"Fully conserved: {len(conserved)} contacts")

# 3. Classification analysis (KIF-style)
classifier = ClassificationAnalyzer(
    results={"StateA": traj_a_result, "StateB": traj_b_result},
    class_names=["StateA", "StateB"]
)
js = classifier.calc_js_distances()
top_discriminating = classifier.get_top_interactions(n=10)
```

## When to Use What?

| Analysis Type | Use Case |
|---------------|----------|
| **Contact Analysis** | Single structure analysis, contact detection |
| **Trajectory Analysis** | MD simulations, dynamic contacts, occupancy |
| **Shared Network (KIN)** | Finding conserved contacts across homologs |
| **Regression (KIF)** | Correlating contacts with conformational changes |
| **Classification (KIF)** | Identifying state-discriminating contacts |
| **Network Operations** | Comparing networks, finding unique/common contacts |
| **Ligand Analysis** | Protein-ligand binding site characterization |

## Architecture

The most used classes import from `kinship` itself: `ContactAnalyzer`, `ContactResult`, `InteractionType`, `Interaction`, `Endpoint`, `MoleculeKind`, `InteractionNetwork`, `KINNetwork`, `KIFNetwork`, `WatConNetwork`, and `ProteinPathNetwork`. Import everything else from the subpackage that holds it, for example `from kinship.analysis import RegressionAnalyzer`.

| Subpackage | Main imports | Purpose |
|---|---|---|
| `kinship.contacts` | `ContactAnalyzer`, `BinaryScorer`, `SigmoidScorer`, `load_legacy`, `load_kin_pdb`, `load_kin_md`, `load_kif` | Detect contacts in structures and trajectories; read KIN/KIF files |
| `kinship.analysis` | `RegressionAnalyzer`, `ClassificationAnalyzer`; collective variables from `kinship.analysis.collective_variables` | Rank contacts against a collective variable or between two states |
| `kinship.kin` | `KINNetwork`, `SharedContact` | Conserved contacts across structures, matched by MSA column |
| `kinship.kif` | `KIFNetwork` | Importance of contacts along a trajectory |
| `kinship.watcon` | `WatConNetwork`, `WaterAnalysisSummary`, `WaterCommonalityResult` | Water contacts, network metrics, and conserved sites |
| `kinship.water` | `WaterSite`, `WaterSiteResult` | Water sites from structures and trajectories (coordinates, clustering, density, water-count limit) |
| `kinship.protein_path` | `ProteinPathNetwork` | Residues that relay paths from distal residues to a functional site |
| `kinship.ligand` | `LigandInteractionAnalyzer`, `LigandInteractionResult` | AP-Net SAPT0 protein–ligand energies |
| `kinship.alignment` | `MSAAligner`, `ResidueMapper`, `superpose`, `fit` | MUSCLE alignment, residue mapping, superposition |
| `kinship.visualization` | `subtract_networks`, `intersect_networks`, `add_networks`, `symmetric_difference`, `write_dual_pymol`, `export_sapt_to_pymol` | Set operations on networks and PyMOL script writers |
| `kinship.preparation` | `prep_topology.labelled_universe`, `prep_topology.coordinate_file` | Chain IDs and prepped PDB/PQR files |
| `kinship.chemistry` | `PROTEIN_RESIDUE_NAMES`, `DEFAULT_CHEMISTRY`, `CustomResidue` | Residue names and chemistry used by the detectors; custom residues are listed in `custom_residues.py` |
| `kinship.core` | `ContactResult`, `InteractionType`, `InteractionNetwork`, `Interaction`, `Endpoint` | Contact results and their serialization, interaction types, the network base class, and a contact with its two endpoints |

`KINNetwork`, `KIFNetwork`, `WatConNetwork`, and `ProteinPathNetwork` extend `InteractionNetwork`. Each writes its PyMOL scripts with `visualize()`, as do `LigandInteractionResult` and the results of the network set operations. Network `visualize()` methods return the paths they wrote.

## Getting Started

Ready to start using KINSHIP? Check out the [Installation Guide](getting-started/installation.md) and [Quick Start Tutorial](getting-started/quickstart.md).

## Citation

If you use KINSHIP in your research, please cite:

**For KIN functionality:**
> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. (2024). "Friends and relatives: insight into conformational regulation from orthologues and evolutionary lineages using KIF and KIN." *Faraday Discussions*, 252, 341-353.

**For KIF functionality:**
> Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes"
