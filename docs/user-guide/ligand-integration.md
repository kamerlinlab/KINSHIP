# Protein-Ligand Complex Analysis

KINSHIP enables unified analysis of protein-protein **and** protein-ligand contacts, allowing you to run KIN/KIF-style analyses on complete molecular complexes.

## Overview

The integration bridges two analysis systems:

| System | What it Analyzes | Scoring Approach |
|--------|------------------|------------------|
| **ContactAnalyzer** | Protein-protein contacts | Geometric + frequency-based |
| **LigandInteractionAnalyzer** | Protein-ligand contacts | AP-Net SAPT0 energies |

The **`analyze_complex()`** method unifies these into a single `ContactResult` that can be used with all KINSHIP tools.

## Key Methods

### `analyze_complex()`

Single entry point for analyzing both PP and PL contacts:

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze protein-ligand complex
result = analyzer.analyze_complex(
    topology="complex.pdb",
    ligand_resname="LIG",          # Required: residue name of ligand
)

print(f"PP contacts: {result.metadata.get('n_pp_contacts')}")
print(f"PL contacts: {result.metadata.get('n_ligand_contacts')}")
print(f"Total: {result.n_interactions}")
```

### `LigandInteractionResult.to_contact_result()`

Convert ligand analysis results to ContactResult format:

```python
from kinship.ligand import LigandInteractionAnalyzer

# Standalone ligand analysis
lig_analyzer = LigandInteractionAnalyzer()
lig_result = lig_analyzer.analyze_pdb("complex.pdb", ligand_resname="ATP")

# Convert to ContactResult
contact_result = lig_result.to_contact_result(
    ligand_resnum=9999,    # Residue number for ligand
    ligand_chain="L",       # Chain ID for ligand
    min_energy=-0.5,        # Energy threshold (kcal/mol)
)
```

### `ContactResult.merge()`

Combine multiple ContactResults:

```python
# Analyze separately
pp_result = analyzer.analyze("complex.pdb")
pl_result = lig_result.to_contact_result()

# Merge
merged = pp_result.merge(pl_result, name="complex_full")
```

## Complete Workflow Example

### Classification: Bound vs Apo State

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

# Initialize
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze bound complex (includes ligand contacts)
bound = analyzer.analyze_complex(
    "bound_complex.pdb",
    ligand_resname="LIG",
)

# Analyze apo structure (PP contacts only)
apo = analyzer.analyze("apo.pdb")

# Classification analysis
classifier = ClassificationAnalyzer(
    results={"bound": bound, "apo": apo},
    class_names=["bound", "apo"]
)

# Top discriminating contacts - may include ligand!
top_contacts = classifier.get_top_interactions(
    n=15,
    method="js_distance"
)

print("Top interactions distinguishing bound from apo:")
for contact, score in top_contacts:
    if contact.endpoint1.number == 9999 or contact.endpoint2.number == 9999:
        print(f"  [LIGAND] {contact.label}: {score:.3f}")
    else:
        print(f"  [PP] {contact.label}: {score:.3f}")
```

### Regression: Correlate with Activity

```python
from kinship.analysis import RegressionAnalyzer

# Analyze multiple complexes
results = {}
activities = {}

for pdb, ic50 in [("complex1.pdb", 0.5), ("complex2.pdb", 2.1), ...]:
    results[pdb] = analyzer.analyze_complex(
        pdb,
        ligand_resname="LIG",
    )
    activities[pdb] = ic50

# Correlation analysis
regressor = RegressionAnalyzer(
    results=results,
    target_values=activities
)

# Find contacts correlated with activity
correlated = regressor.get_top_correlated(
    n=10,
    method="linear"
)

for contact, corr in correlated:
    print(f"{contact.label}: r = {corr:.3f}")
```

### Conservation Analysis with Ligand

```python
from kinship.kin import KINNetwork

# Analyze multiple orthologs with same ligand
kin = KINNetwork("orthologs")
for species in ["human", "mouse", "rat"]:
    result = analyzer.analyze_complex(
        f"{species}_complex.pdb",
        ligand_resname="LIG",
    )
    kin.add_structure(species, interactions=result.interactions)

# Conservation analysis (matches contacts by identical residue numbering)
conserved = kin.find_conserved_interactions(min_conservation=0.8)

# Conserved ligand contacts
for contact in conserved:
    if contact.endpoint1.number == 9999 or contact.endpoint2.number == 9999:
        print(f"Conserved ligand contact: {contact.label}")
```

Without `align()`, `KINNetwork` matches contacts by identical endpoints, so the orthologs must share residue numbering. After `align()`, contacts are matched by MSA column, and contacts to a ligand residue that is not in the alignment are left out.

## Energy-Based Filtering

Ligand contacts include SAPT0 energy decomposition in metadata:

```python
# Access ligand energy components
for interaction in result.interactions:
    if 'total_energy' in interaction.metadata:
        meta = interaction.metadata
        print(f"{interaction.label}:")
        print(f"  Total: {meta['total_energy']:.2f} kcal/mol")
        print(f"  Elst:  {meta['elst']:.2f}")
        print(f"  Exch:  {meta['exch']:.2f}")
        print(f"  Ind:   {meta['ind']:.2f}")
        print(f"  Disp:  {meta['disp']:.2f}")
```

Filter by energy:

```python
# Strong interactions only
strong = [i for i in result.interactions 
          if i.metadata.get('total_energy', 0) < -2.0]
```

## Limitations

1. **Trajectory analysis**: With a trajectory, ligand contacts come from `LigandInteractionAnalyzer.analyze_trajectory` on the same frames as the protein contacts (`stride`), one frame at a time. Each frame runs AP-Net, so use a stride that keeps the run time reasonable.

2. **AP-Net requirement**: Ligand analysis requires the AP-Net model files. See [Ligand Analysis](ligand.md) for setup instructions.

3. **Energy vs frequency**: PP contacts use frequency-based scores, while PL contacts use energy-based scores. Be aware of this difference when interpreting merged results.

## API Reference

### `ContactAnalyzer.analyze_complex()`

```python
def analyze_complex(
    self,
    topology: str,
    ligand_resname: str,
    trajectory: Optional[str] = None,
    ligand_analyzer: Optional[LigandInteractionAnalyzer] = None,
    apnet_model_dir: Optional[str] = None,
    ligand_resnum: int = 9999,
    min_ligand_energy: float = -0.5,
    **kwargs,
) -> ContactResult:
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `topology` | `str` | Path to structure file |
| `ligand_resname` | `str` | Residue name of ligand (e.g., "LIG", "ATP") |
| `trajectory` | `Optional[str]` | Path to trajectory (optional) |
| `ligand_analyzer` | `Optional[LigandInteractionAnalyzer]` | Pre-configured analyzer |
| `apnet_model_dir` | `Optional[str]` | Override for `AP-Net/models` next to the kinship package |
| `ligand_resnum` | `int` | Residue number for ligand (default: 9999) |
| `min_ligand_energy` | `float` | Energy threshold (default: -0.5 kcal/mol) |
| `**kwargs` | | Additional args for `analyze()` |

### `LigandInteractionResult.to_contact_result()`

```python
def to_contact_result(
    self,
    ligand_resnum: int = 9999,
    ligand_chain: str = "L",
    min_energy: float = -0.5,
) -> ContactResult:
```

### `ContactResult.merge()`

```python
def merge(
    self,
    other: "ContactResult",
    name: Optional[str] = None,
) -> "ContactResult":
```
