# Ligand Interaction Analysis

Analyze protein-ligand interactions using AP-Net SAPT0 energy decomposition.

## Overview

The ligand module provides detailed protein-ligand interaction analysis:

- **AP-Net Predictions**: Machine learning-based SAPT0 energy decomposition
- **Energy Components**: Electrostatic, exchange, induction, dispersion
- **Interaction Classification**: Automatic type assignment based on energy profile
- **Binding Site Analysis**: Identify key residues in the binding site

## Basic Workflow

### Analyzing a Complex

```python
from kinship.ligand import LigandInteractionAnalyzer

# Models are AP-Net/models next to the kinship package.
analyzer = LigandInteractionAnalyzer(
    distance_cutoff=8.0,
    energy_threshold=-0.1,
)

# Analyze protein-ligand complex
result = analyzer.analyze_pdb(
    pdb_path="complex.pdb",
    ligand_resname="LIG",
    protein_chain="A",
    binding_site_radius=6.0,
)

# View results
print(f"Total energy: {result.total_energy:.2f} kcal/mol")
print(f"Residues in binding site: {len(result.residue_interactions)}")
```

## LigandInteractionAnalyzer

### Configuration

```python
from kinship.ligand import LigandInteractionAnalyzer

analyzer = LigandInteractionAnalyzer(
    classifier=None,  # Use default classifier
    distance_cutoff=8.0,  # Maximum interaction distance (Å)
    energy_threshold=-0.1,  # Minimum energy for detection (kcal/mol)
)
```

### Analysis Parameters

```python
result = analyzer.analyze_pdb(
    pdb_path="complex.pdb",
    ligand_resname="PTR",      # Ligand residue name
    protein_chain="A",         # Protein chain ID
    binding_site_radius=6.0,   # Radius around ligand (Å)
    ligand_name=None,          # Optional name override
    protein_name=None,         # Optional name override
    keep_atom_pairs=False,     # Store raw atom-pair data
)
```

### Trajectories

```python
result = analyzer.analyze_trajectory(
    "complex.prmtop", "complex.xtc",
    ligand_resname="LIG",
    ligand_resid=301,          # needed when there is more than one copy
    stride=50,                 # frames 0, 50, 100, ...
    snapshot_dir=None,         # set a path to keep the frame PDBs
)
```

Each strided frame is written to a PDB of the whole structure without waters,
then `analyze_pdb` analyzes the `ligand_resid` copy, one frame at a time. Other
copies of the ligand stay in the file and are listed as not protein. The result is
a `LigandInteractionResult` of means over the frames:

- A residue or ligand atom with no contact in a frame counts as 0 in the mean.
- `ri.occupancy` is the fraction of frames in which the residue is a contact.
  Its type and contact atoms are the most common over those frames.
- `result.frame_energies` has one row per frame and residue, zeros included,
  for spreads and time series.
- `summary()`, `visualize()`, and `to_contact_result()` work on the means.
  `to_contact_result()` also gives per-frame scores (1 where the frame energy
  is at or below `min_energy`), so ligand contacts vary across frames in KIF.

Each frame runs the full AP-Net ensemble; time one frame before choosing a
stride.

If the topology has no chain IDs (a prmtop, for example), they are assigned
with the same rule ContactAnalyzer and WatCon use, and frame 0 is written to
`<topology>_prepped.pdb` (`result.metadata["prepped_pdb"]`). The snapshots
carry the same chains, so ligand, protein, and water contacts name residues the
same way. `analyze_pdb` does the same for a PDB without chain IDs. For
`visualize()`, load any snapshot PDB.

## LigandInteractionResult

### Energy Components

```python
# Total interaction energy
print(f"Total: {result.total_energy:.2f} kcal/mol")

# Energy breakdown
print(f"Electrostatic: {result.total_elst:.2f} kcal/mol")
print(f"Exchange: {result.total_exch:.2f} kcal/mol")
print(f"Induction: {result.total_ind:.2f} kcal/mol")
print(f"Dispersion: {result.total_disp:.2f} kcal/mol")
```

### Residue-Level Interactions

```python
# Iterate over interacting residues
for ri in result.residue_interactions:
    print(f"{ri.residue_id}:")
    print(f"  Type: {ri.interaction_type.to_string()}")
    print(f"  Distance: {ri.distance:.2f} Å")
    print(f"  Energy: {ri.total_energy:.2f} kcal/mol")
    print(f"  Components: Elst={ri.elst:.2f}, Exch={ri.exch:.2f}, "
          f"Ind={ri.ind:.2f}, Disp={ri.disp:.2f}")
```

### Filtering Interactions

```python
# Get top interactions by energy
top_10 = result.get_top_interactions(n=10, by='total_energy')

# Filter by interaction type
from kinship import InteractionType
hbonds = result.get_interactions_by_type(InteractionType.HBOND)

# Filter by distance
close_contacts = [ri for ri in result.residue_interactions 
                  if ri.distance <= 4.0]
```

## SAPT Energy Components

AP-Net predicts SAPT0 energy decomposition:

| Component | Physical Meaning |
|-----------|-----------------|
| **Electrostatic** | Coulomb interaction between charge distributions |
| **Exchange** | Pauli repulsion from electron overlap |
| **Induction** | Polarization and charge transfer |
| **Dispersion** | London dispersion (van der Waals attraction) |

### Interpreting Energy Profiles

```python
# Example: Analyzing interaction character
for ri in result.residue_interactions[:5]:
    # Determine dominant component
    attractive = {
        'elst': ri.elst if ri.elst < 0 else 0,
        'ind': ri.ind if ri.ind < 0 else 0,
        'disp': ri.disp if ri.disp < 0 else 0,
    }
    dominant = min(attractive, key=attractive.get)
    
    print(f"{ri.residue_id}: {ri.total_energy:.2f} kcal/mol "
          f"(dominant: {dominant})")
```

**Typical Patterns:**

| Interaction Type | Dominant Components |
|-----------------|---------------------|
| Salt Bridge | Strong electrostatic |
| Hydrogen Bond | Electrostatic + induction |
| Hydrophobic | Dispersion |
| π-π Stacking | Dispersion + electrostatic |

## Interaction Classification

### Automatic Classification

```python
from kinship.ligand import InteractionClassifier

# Create classifier with custom thresholds
classifier = InteractionClassifier(
    elst_threshold=-2.0,   # Salt bridge threshold
    disp_threshold=-0.5,   # Hydrophobic threshold
    hbond_threshold=-1.5,  # H-bond threshold
    energy_threshold=-0.1, # Minimum interaction energy
    distance_cutoff=5.0,   # Maximum distance
)

# Use with analyzer
analyzer = LigandInteractionAnalyzer(classifier=classifier)
```

### Classification Rules

The classifier uses SAPT components to assign types:

1. **Salt Bridge**: Strong electrostatic (< -2 kcal/mol) with charged atoms
2. **Hydrogen Bond**: Significant Elst + Ind with H-bond geometry
3. **Hydrophobic**: Dispersion-dominated C-C interactions
4. **π-π Stacking**: Dispersion between aromatic rings
5. **Cation-π**: Electrostatic + dispersion (cation near aromatic)
6. **VDW**: Other attractive interactions

## Visualization

### PyMOL Export

```python
# One script per SAPT0 component; red attractive, gray zero, blue repulsive
paths = result.visualize("results/site.pml", scale=5.0)
```

See [Visualization](visualization.md#binding-site-with-sapt-coloring) for the
color scale and output files.

### Using with Full Network Export

```python
from kinship.contacts import ContactAnalyzer
from kinship.ligand import LigandInteractionAnalyzer

# Analyze protein-protein contacts
pp_analyzer = ContactAnalyzer(scoring="binary")
pp_result = pp_analyzer.analyze("complex.pdb")

# Analyze protein-ligand contacts
pl_analyzer = LigandInteractionAnalyzer()
pl_result = pl_analyzer.analyze_pdb(
    "complex.pdb",
    ligand_resname="LIG",
    binding_site_radius=6.0,
)

# Export combined network (see PTP example for full implementation)
```

## Binding Site Analysis

### Identifying Key Residues

```python
# Sort residues by interaction strength
sorted_residues = sorted(
    result.residue_interactions,
    key=lambda x: x.total_energy
)

print("Top interacting residues:")
for ri in sorted_residues[:10]:
    print(f"  {ri.residue_id}: {ri.total_energy:.2f} kcal/mol")
```

### Energy Decomposition by Residue

```python
import matplotlib.pyplot as plt
import numpy as np

# Get top 10 residues
top_10 = result.get_top_interactions(n=10, by='total_energy')

# Prepare data
labels = [ri.residue_id.split('-')[1] for ri in top_10]
elst = [ri.elst for ri in top_10]
exch = [ri.exch for ri in top_10]
ind = [ri.ind for ri in top_10]
disp = [ri.disp for ri in top_10]

# Stacked bar chart
x = np.arange(len(labels))
width = 0.6

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x, elst, width, label='Electrostatic', color='blue')
ax.bar(x, exch, width, bottom=elst, label='Exchange', color='red')
ax.bar(x, ind, width, bottom=np.array(elst)+np.array(exch), 
       label='Induction', color='green')
ax.bar(x, disp, width, 
       bottom=np.array(elst)+np.array(exch)+np.array(ind),
       label='Dispersion', color='orange')

ax.set_ylabel('Energy (kcal/mol)')
ax.set_xlabel('Residue')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45)
ax.legend()
ax.axhline(0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig('binding_site_energies.png', dpi=150)
plt.show()
```

## Comparing Binding Sites

### Multiple Ligands/Structures

```python
# Analyze multiple complexes
results = {}
for pdb_file in ["complex1.pdb", "complex2.pdb", "complex3.pdb"]:
    result = analyzer.analyze_pdb(
        pdb_file,
        ligand_resname="LIG",
        binding_site_radius=6.0,
    )
    results[Path(pdb_file).stem] = result

# Compare binding site residues
binding_sites = {}
for name, result in results.items():
    residues = set(ri.residue_id.split('-')[1] 
                   for ri in result.residue_interactions
                   if ri.total_energy < -0.5)
    binding_sites[name] = residues

# Find common binding site residues
common = set.intersection(*binding_sites.values())
print(f"Common binding site residues: {common}")
```

## Best Practices

### 1. Structure Preparation

- Include hydrogen atoms (required for accurate predictions)
- Only protein residues are paired with the ligand: names in
  `kinship.chemistry.PROTEIN_RESIDUE_NAMES`, or any residue with N, CA, and C
  backbone atoms (modified amino acids such as MSE). ATOM/HETATM records do not
  matter. Ions, cofactors, and other ligands within `binding_site_radius` are
  left out and listed in `result.metadata["excluded_residues"]` and
  `result.summary()`. Waters are handled by WatCon instead.
- AP-Net only models H, C, N, O, F, and S. Atoms of any other element (P, Cl,
  Br, I, metals) or with a blank element column are left out of the energies.
  `analyze_pdb` then raises an `APNetIgnoredAtomsWarning` listing them, and
  `result.summary()` repeats the list
  (`result.metadata["ignored_ligand_atoms"]`, `["ignored_protein_atoms"]`)
- Ensure ligand has correct protonation state
- Remove waters unless analyzing water-mediated contacts

### 2. Binding Site Radius

```python
# Start with 6-8 Å for typical drug-like ligands
# Use larger radius for extended ligands
binding_site_radius = 6.0  # Recommended default
```

### 3. Energy Thresholds

```python
# Significant interactions: < -0.5 kcal/mol
# Strong interactions: < -2.0 kcal/mol
# Dominant interactions: < -5.0 kcal/mol
```

## Next Steps

- [Visualization](visualization.md) - Visualize binding sites
- [PTP Example](../examples/ptp-analysis.md) - Complete ligand analysis workflow
- [Shared Network](kin.md) - Compare binding sites across homologs


<!-- MERGE: content below is from ligand-integration.md; to be reworked in phase 3 -->

# Protein-Ligand Complex Analysis

KINSHIP finds protein–ligand contacts in two ways:

| | Geometric (`ContactAnalyzer`) | AP-Net (`LigandInteractionAnalyzer`) |
|---|---|---|
| What it measures | Hydrogen bonds, salt bridges, hydrophobic, π–π, cation–π, and van der Waals contacts | SAPT0 interaction energy per residue (kcal/mol) |
| Ligand partners | Protein, nucleic acid, waters, water sites | Protein residues |
| Elements | Any | H, C, N, O, F, S only |
| When it runs | Whenever the ligand is named in `ligands=` | Only when you call it |

AP-Net is never run for you: a ligand with elements it cannot model would
silently lose those atoms from every energy. Call `LigandInteractionAnalyzer`
yourself when you want energies, and merge them in as below.

## Geometric ligand contacts

Name each ligand. Ligands are never detected automatically, so a structure
with several ligands, cofactors, or crystallization additives never includes
one by accident.

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("complex.pdb", ligands=["LIG"])
```

Ligand endpoints have kind `ligand`, part `whole`, and the ligand's own
residue name, number, and chain. The ligand's atom roles (donors, acceptors,
charged groups, aromatic rings, hydrophobic atoms) come from its bonds and
hydrogens; see the README section on ligands for the rules and warnings.

The networks pass `ligands=` through:

```python
from kinship.kin import KINNetwork
from kinship.kif import KIFNetwork
from kinship.watcon import WatConNetwork

kin = KINNetwork.from_structures(["bound1.pdb", "bound2.pdb"], ligands=["LIG"])
kif = KIFNetwork()
kif.add_trajectory("system.prmtop", "traj.dcd", target_values=rmsd, ligands=["LIG"])
watcon = WatConNetwork()
watcon.add_structure("site", topology="complex.pdb", ligands=["LIG"])
```

### Comparing different ligands

Give ligands a shared label to compare them across structures:

```python
result = analyzer.analyze("complex_atp.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})
```

The label is kept in `endpoint.attributes["ligand_label"]`.

## AP-Net energies

```python
from kinship.ligand import LigandInteractionAnalyzer

energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="LIG")
print(energies.summary())
contacts = energies.to_contact_result(min_energy=-0.5)
```

`to_contact_result()`:

- uses the analyzed ligand residue (`NAME-NUM-CHAIN`) as the ligand endpoint,
  so it is the same node as the geometric analysis. When several copies were
  analyzed together, pass `ligand_residue="LIG-301-A"`.
- keeps contacts at or below `min_energy` (kcal/mol).
- labels the protein endpoint `mc` when the closest protein atom is in the
  backbone and `sc` otherwise. The contact atoms are in
  `metadata["ligand_atoms"]` and `metadata["protein_atom"]`, not in the contact
  identity, so the same residue contact made through different atoms in two
  structures is one contact.
- scores a trajectory by presence: 1 in frames where the energy is at or below
  `min_energy`. A single structure has no score table.
- puts the SAPT0 total energies in the `"sapt_energy"` score channel:

```python
contacts.get_score_channel("sapt_energy")   # frames x contacts, kcal/mol
contacts.interactions[0].metadata["elst"]   # components of the mean energy
```

## Merging geometric and AP-Net contacts

```python
geometric = analyzer.analyze("complex.pdb", ligands=["LIG"])
merged = geometric.merge(contacts)
```

- AP-Net contacts replace the geometric contacts between that ligand and its
  non-water partners.
- Ligand–water and water-site contacts are kept and attached to the same
  ligand node.
- Scores: geometric contacts keep their scores (for example sigmoid
  occupancy); AP-Net contacts are presence per frame. A single-structure
  result merged into a trajectory counts as present on every frame.
- The `"sapt_energy"` channel has the AP-Net energies and NaN for every other
  contact.

The merged result works with KIN, KIF, classification, regression, and
network operations like any other `ContactResult`.

## With and without ligands

`without_ligands()` drops every contact that involves a named ligand. Score
columns and score channels follow their contacts.

```python
protein_only = merged.without_ligands()
kin_protein = kin.without_ligands()      # also KIFNetwork and WatConNetwork
```

A network copy shares the original's alignment, target values, and water
coordinates. Values computed from the old results (KIF importance scores,
WatCon summaries) are cleared and recomputed on request.

## Ligands in aligned KIN networks

After `align()`, protein and nucleic-acid residues are matched by MSA column.
A ligand is not in the alignment, so it is matched by its label (from the
`ligands={...}` dict) or its residue name: `msa_pos` is `("ligand", "LIG")` on
that side. The same ligand–residue contact is then conserved across structures
even when the ligand's residue number differs, and a ligand number is never
read as a protein residue. `find_conserved_interactions(structure=...)`
projects a ligand contact onto that structure's ligand at the same position.
In PyMOL, ligand dashes end at the ligand's heavy-atom center.

Copies of a ligand in different chains, such as one ATP in each chain of a
dimer, stay apart. The copy in the structure's main chain (the chain with the
most contacts), or the only copy, is `("ligand", "LIG")`, so it matches
across structures even when their chain letters differ. Every other copy is
`("ligand", "LIG", chain)` and matches the copy in the same chain of another
structure. Two copies in the same chain share one position.

## Ligands in protein path networks

`ProteinPathNetwork` leaves ligands out unless they are named. With
`ligands=`, each named ligand is a node joined by its contacts:

```python
from kinship.protein_path import ProteinPathNetwork

paths = ProteinPathNetwork.from_structure("complex.pdb", ligands=["GTP", "MG"])
profile = paths.communication_profile(sinks=["GTP"])
```

A ligand can carry a path from one residue to another and can be a sink or
seed (by node id, `"GTP-179-A"`, or residue name, `"GTP"`). Only protein
residues are ranked: ligand nodes are not sources, have no row in
`rank_nodes()` or `communication_profile()`, and have no sphere in the PyMOL
scripts. Path dashes end at the ligand's heavy-atom center. See
[Protein Path Network](protein-path.md#ligand-nodes).

## PyMOL and chains

Ligand dashes and centers select the ligand by residue number, name, and
chain, so copies in different chains are drawn separately. When chains were
missing and KINSHIP assigned them, load the prepped file it wrote
(`result.metadata["prepped_pdb"]`, a `_prepped.pdb` or `_prepped.pqr`) in
PyMOL, since the original file has no chains to match.

## Limitations

1. **AP-Net elements**: H, C, N, O, F, and S. Other atoms are left out of the
   energies with a warning. See [Ligand Analysis](ligands.md) for setup.
2. **Trajectory cost**: AP-Net runs once per analyzed frame; choose a stride
   that keeps the run time reasonable.
3. **Ligand–nucleobase stacking** is not detected yet; a warning appears when
   ligands and nucleic acids are analyzed together.
4. **Metal ions**: metal coordination is not detected. A named metal ion (or a
   ligand with a metal atom) has no atom role, so its contacts are labelled
   vdW, with a warning.
5. **Fast trajectory analysis** identifies residues by number, so named
   ligands must not share a number with a protein or nucleic-acid residue or
   with each other (one ATP 401 in each chain of a dimer). Renumber them or
   use `fast=False`.

## API Reference

### `LigandInteractionResult.to_contact_result()`

```python
def to_contact_result(
    self,
    min_energy: float = -0.5,
    ligand_residue: Optional[str] = None,
) -> ContactResult:
```

### `ContactResult.merge()`

```python
def merge(
    self,
    other: "ContactResult",
    name: str = "merged",
) -> "ContactResult":
```
