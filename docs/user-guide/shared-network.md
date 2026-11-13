# Shared Network Analysis (KIN-style)

Identify evolutionarily conserved interactions across homologous protein structures using MSA-based alignment.

## Overview

The shared network analysis implements the KIN (Key Interaction Networks) approach:

1. **Multi-structure Analysis**: Analyze contacts in multiple homologous structures
2. **MSA Alignment**: Align residues using multiple sequence alignment
3. **Conservation Detection**: Find contacts present across structures
4. **Network Comparison**: Identify shared vs unique interaction patterns

## Network Categories

When comparing contact networks across multiple structures, contacts fall into several categories:

| Category | Description | Use Case |
|----------|-------------|----------|
| **Conserved Network** | Contacts in ALL structures (100% conservation) | Core structural/functional contacts |
| **Highly Conserved** | Contacts in ≥80% of structures | Important but with some variation |
| **Shared Contacts** | Contacts in ≥2 structures | Partially conserved interactions |
| **Unique Contacts** | Contacts in only 1 structure | Structure-specific features |
| **Missing Contacts** | Conserved contacts absent from a specific structure | Structural differences |

## Basic Workflow

### Complete Example

```python
from pathlib import Path
from kinship import InteractionType
from kinship.kin import KINNetwork

# Define structures to compare
pdb_files = [
    Path("protein1.pdb"),
    Path("protein2.pdb"),
    Path("protein3.pdb"),
]

# Analyze contacts in each structure and align their sequences
kin = KINNetwork.from_structures(
    pdb_files,
    chain="A",
    verbose=True,
    contact_analyzer_config={
        "scoring": "binary",
        "interaction_types": [
            InteractionType.SALT_BRIDGE,
            InteractionType.HBOND,
            InteractionType.HYDROPHOBIC,
            InteractionType.PI_PI,
            InteractionType.CATION_PI,
        ],
    },
)

# View summary (contact in ≥2 structures = "shared")
print(kin.summary(min_structures=2))
```

## Conserved networks across homologs (KINNetwork)

### Configuration

```python
from kinship.kin import KINNetwork

kin = KINNetwork.from_structures(
    pdb_files,
    names=None,              # Structure IDs (default: file stems)
    chain="A",               # Chain whose sequence is aligned
    align=True,              # Run the MSA after contact analysis
    muscle_exe="muscle",     # Path to MUSCLE executable
    aligner="auto",          # "auto", "pairwise", "muscle" or "structure"
    verbose=True,            # Print progress
    contact_analyzer_config={
        "scoring": "binary",        # "binary" or "sigmoid"
        "interaction_types": None,  # All types (or specify list)
    },
)
```

`min_structures` is not set when the network is built. It is an argument of `shared_contacts()`, `summary()`, `to_dataframe()`, and `project_to_structure()`, and defaults to 2. `visualize()` takes `min_conservation` instead.

### Building the network by hand

```python
from kinship.alignment.msa import MSAAligner

kin = KINNetwork("homologs")
kin.add_structure("protein1", topology="protein1.pdb")
kin.add_structure("protein2", topology="protein2.pdb")
kin.add_structure("protein3", topology="protein3.pdb")

kin.align(chain="A")  # Runs MUSCLE

# Or reuse a precomputed alignment whose sequence names are the structure IDs
kin.align(chain="A", msa=MSAAligner().load("family.fasta"))
```

`align()` also accepts `residue_maps=` (sequence index to `(resname, PDB number)` per structure) when the residue numbering should not be read from the structure files.

Sequences are read with MDAnalysis from any topology (PDB, prmtop, psf, tpr). `aligner` picks the alignment:

| `aligner` | Two structures | Three or more |
|---|---|---|
| `"auto"` (default) | pairwise BLOSUM62 | MUSCLE |
| `"pairwise"` | pairwise BLOSUM62 | error |
| `"muscle"` | MUSCLE | MUSCLE |
| `"structure"` | CE structural alignment | CE structural alignment |

The pairwise alignment has free end gaps, so a shorter protein aligned to a longer homolog leaves the extra residues as one overhang. MUSCLE penalises end gaps and can scatter the shorter protein's ends across the longer one's extra residues. MUSCLE is looked up as `muscle_exe` as given, then `PATH`, then the running Python's folder; when it is needed and missing or fails, `align()` raises an error. With `"structure"`, each structure is aligned to the reference (the first structure, or `reference=`) by CE (Combinatorial Extension) on its CA atoms, and residues that superpose onto the same reference residue share a column; a residue that pairs with no reference residue gets a column of its own. Use it when the sequences are too divergent for a sequence alignment to be trusted. Each structure needs at least 16 residues with a CA atom. `kin.metadata["alignment_method"]` records the method. `selections={"id": "resid 1:250"}`, or a list of selections joined in order, aligns chosen residues in place of `chain`.

Residues are matched to alignment columns by chain and number. A contact with a residue in a chain that was not aligned is left out of the comparison, so in a dimer aligned on chain A, chain B's contacts are not counted as chain A's. To compare both chains, align both: `selections={"id": ["chainID A", "chainID B"]}` for each structure. A topology without chain IDs is labelled the way contact analysis labels it: the first residue with each number is chain A, the next B.

### Comparing two structures side by side

`kin.compare()` returns one row per aligned contact: `present_in` (`"both"`, `"<id> only"`, or the structures that have it), whether a ligand is involved, the MSA positions, and for each structure the residues (`ASN261-DHA499`, or the residues at those columns when the contact is absent), the interaction type, and the occupancy. `type_changed` marks contacts present in every structure with different types. `SharedContact` carries the same per-structure `occupancies` and `pdb_names`.

`kin.subtract(a, b, match_type=False)` gives the contacts of `a` missing from `b` and writes them with `.visualize()`. Water sites are compared by position after superposing the structures on CA atoms matched by MSA column. A topology without coordinates (prmtop, psf) uses the prepped PDB or PQR that contact analysis wrote beside it.

### How contacts are matched

- **Aligned** (after `align()` or `from_structures()`): a contact is the pair of MSA columns of its two residues, whatever the interaction type. Each structure's type is kept in `SharedContact.interaction_types`.
- **Unaligned**: contacts match only by exact endpoint identity (name, number, chain, part) and type. Use this for an ensemble of one protein that shares one numbering.

Water contacts are left out of `shared_contacts()`; use [`WatConNetwork`](watcon.md) for conserved water sites.

### Properties

```python
# Number of structures analyzed
print(f"Structures: {len(kin.results)}")

# List of structure names
print(f"Names: {kin.get_structure_ids()}")

# Number of shared contacts
print(f"Shared contacts: {len(kin.shared_contacts())}")

# Per-structure ContactResult and the alignment
contacts = kin.results["protein1"]
msa = kin.alignment.msa
```

## Identifying Network Categories

`kin.shared_contacts()` returns `SharedContact` objects in MSA space, most conserved first. `kin.find_conserved_interactions()` returns `Interaction` objects in one structure's numbering, with `occupancy` set to the conservation fraction and `metadata` holding `"structures"`, `"msa_pos1"`, `"msa_pos2"`, and `"projected"`.

### Conserved Network (100% Conservation)

Contacts present in ALL structures - the core interaction network:

```python
# Get fully conserved contacts, numbered for protein1
conserved = kin.find_conserved_interactions(1.0, structure="protein1")
print(f"Contacts in ALL {len(kin.results)} structures: {len(conserved)}")

for interaction in conserved[:5]:
    md = interaction.metadata
    print(f"  MSA({md['msa_pos1']}, {md['msa_pos2']}) - {interaction.to_string()}")
```

### Highly Conserved (≥80% Conservation)

```python
# Contacts in ≥80% of structures
highly_conserved = [c for c in kin.shared_contacts() if c.conservation_score >= 0.8]
print(f"Highly conserved: {len(highly_conserved)} contacts")

# Get conservation breakdown
for contact in highly_conserved:
    pct = contact.conservation_score * 100
    print(f"  {contact.msa_pos1}-{contact.msa_pos2}: {pct:.0f}% ({contact.n_structures}/{len(kin.results)})")
```

### Shared Contacts (≥N Structures)

```python
# All shared contacts (in ≥min_structures)
shared = kin.shared_contacts(min_structures=2)
print(f"Contacts in ≥2 structures: {len(shared)}")

# Filter by conservation threshold
threshold_50 = [c for c in shared if c.conservation_score >= 0.5]
print(f"Contacts in ≥50% of structures: {len(threshold_50)}")
```

### Structure-Specific (Unique) Contacts

Contacts present in only ONE structure:

```python
all_contacts = kin.shared_contacts(min_structures=1)

for structure_name in kin.get_structure_ids():
    unique = [
        c for c in all_contacts
        if c.structures == {structure_name}
    ]
    print(f"{structure_name}: {len(unique)} unique contacts")
```

To list every shared contact a structure takes part in, use `[c for c in kin.shared_contacts() if structure_name in c.structures]`.

### Missing Contacts

Contacts conserved in other structures but absent from a specific one:

```python
# Find contacts missing from a specific structure
target_structure = "protein3"

missing = kin.find_missing_interactions(target_structure, min_conservation=0.67)  # In 2/3 structures

print(f"Contacts conserved in others but missing from {target_structure}:")
for interaction in missing:
    present_in = ", ".join(interaction.metadata["structures"])
    print(f"  {interaction.to_string()} - present in: {present_in}")
```

The missing contacts are numbered for the target structure; contacts on a gap in the target are left out.

## Conservation Analysis

### Conservation Score

Each shared contact has a conservation score (0.0 to 1.0):

```python
total = len(kin.results)
for contact in kin.shared_contacts():
    score = contact.conservation_score
    n = contact.n_structures
    
    if score >= 1.0:
        label = "FULLY CONSERVED"
    elif score >= 0.8:
        label = "Highly conserved"
    elif score >= 0.5:
        label = "Partially conserved"
    else:
        label = "Variable"
    
    print(f"  {contact.msa_pos1}-{contact.msa_pos2}: {score:.0%} ({n}/{total}) - {label}")
```

### Conservation by Interaction Type

```python
from collections import Counter

# Count conservation by type
type_counts = Counter()
for contact in kin.shared_contacts():
    if contact.conservation_score >= 0.8:
        type_counts[contact.get_dominant_type()] += 1

print("Highly conserved contacts by type:")
for int_type, count in type_counts.most_common():
    print(f"  {int_type}: {count}")
```

## Converting to DataFrame

```python
# Get shared contacts as DataFrame
df = kin.to_dataframe(min_structures=2)

# Columns:
# - msa_pos1, msa_pos2: MSA alignment positions
# - n_structures: Number of structures with contact
# - conservation_score: Fraction of structures
# - dominant_type: Most common interaction type
# - structures: Comma-separated structure names

# Filter highly conserved
highly_conserved = df[df['conservation_score'] >= 0.8]

# Export to CSV
df.to_csv("shared_contacts.csv", index=False)
```

## Projecting to Structure Coordinates

Map MSA positions back to PDB residue numbers for a specific structure:

```python
# Get contacts in PDB numbering for a specific structure
projected = kin.project_to_structure("protein1")

for contact in projected[:10]:
    print(f"Residues {contact['res1']}-{contact['res2']}: "
          f"{contact['type']} (conservation: {contact['conservation_score']:.0%})")
```

## Visualization

### Export to PyMOL

```python
# Contacts in ≥80% of structures
paths = kin.visualize(
    "conserved_contacts.pml",
    structure="protein1",
    min_conservation=0.8,  # Defaults to kin.conserved_threshold (0.5)
)
# visualization/conserved_contacts_kin_conservation_interactions.pml
# visualization/conserved_contacts_kin_conservation_residues.pml

# Every contact
kin.visualize("full_network.pml", structure="protein1", min_conservation=0.0)
```

`visualize()` draws `find_conserved_interactions(min_conservation, structure=...)`
in that structure's numbering. Contacts the structure lacks are drawn on its
residues at the same MSA columns. Dash radius and sphere size follow
conservation. An aligned network needs `structure=`; load that structure in
PyMOL. `color_by_type=False` draws every dash red, and `ligand_color_by` is
passed to `export_interactions_to_pymol`.

## MSA-Based Alignment

### How It Works

1. **Sequence Extraction**: Extract sequences from PDB files
2. **Sequence Alignment**: Pairwise for two structures, MUSCLE for more
3. **Position Mapping**: Map PDB residue numbers to MSA positions
4. **Contact Mapping**: Compare contacts in MSA space

### Example with Different Numbering

```python
# Structures with different residue numbering
# Protein1: MET1, SER2, ...
# Protein2: MET3, SER4, ...  (offset by 2)
# Protein3: VAL1, SER2, ...  (different N-terminus)

# MSA alignment handles this automatically
kin = KINNetwork.from_structures(
    [protein1, protein2, protein3],
    chain="A",
)

# Contacts are compared in MSA-aligned space
for contact in kin.shared_contacts():
    if contact.conservation_score < 0.8:
        continue
    print(f"MSA positions: {contact.msa_pos1}-{contact.msa_pos2}")
    print(f"  Structures: {contact.structures}")
    print(f"  PDB positions per structure: {contact.pdb_positions}")
```

## Subtracting Aligned Structures

Contacts in one structure whose MSA columns are absent from another:

```python
only_in_1 = kin.subtract("protein1", "protein2")
only_in_1.visualize("only_in_protein1.pml")
print(only_in_1.summary())
```

`kin.subtract` accepts `name_a`, `name_b`, `match_type`, `site_cutoff`, and `tolerance`, and returns a `NetworkOperationResult` numbered for the structure subtracted from. Unlike `shared_contacts()`, it compares interaction types (`match_type=True`), treating a hydrophobic contact and a side-chain van der Waals contact on the same columns as one. See [Network Operations](network-operations.md).

### Borderline contacts

Contacts are detected with hard cutoffs, so a contact can be "missing" from the other structure only because the same residues sit a few hundredths of an Å past the cutoff there. Each subtracted protein contact reports `b_distance`, the closest distance between the residues on the same MSA columns in the other structure (measured over the atoms the detector uses), and `b_structure`:

```python
df = kin.subtract("protein1", "protein2").to_dataframe()
df[["res1", "res2", "type", "distance", "b_distance"]]

# Drop van der Waals and hydrophobic contacts still within cutoff + 0.5 Å in protein2
only_in_1 = kin.subtract("protein1", "protein2", tolerance=0.5)
```

`tolerance` never drops hydrogen bonds, salt bridges, or aromatic contacts, because those also depend on angles or chemistry.

!!! warning "Protonate every structure the same way"
    Hydrogen bonds require a D–H···A angle within 45° of linear, so they depend on where hydrogens were placed. Structures protonated with different tools (for example AMBER `tleap` and `reduce`) can differ by 20–30° at the same heavy-atom geometry. The contact is then labeled a hydrogen bond in one structure and a van der Waals contact in the other, and `subtract` reports it as a difference.

## Combined KIN + KIF Analysis

Compare evolutionarily conserved contacts with functionally important ones:

```python
from kinship.contacts import ContactAnalyzer
from kinship.kin import KINNetwork
from kinship.analysis import RegressionAnalyzer

# KIN: Find conserved contacts across homologs, numbered for human
kin = KINNetwork.from_structures(["human.pdb", "mouse.pdb", "yeast.pdb"], chain="A")
conserved_pairs = {
    frozenset((i.endpoint1.number, i.endpoint2.number))
    for i in kin.find_conserved_interactions(0.8, structure="human")
}

# KIF: Find functionally important contacts
analyzer = ContactAnalyzer(scoring="sigmoid")
traj_result = analyzer.analyze("human.prmtop", "human_md.dcd")
from kinship.analysis.collective_variables import extract_rmsd
rmsd = extract_rmsd(analyzer.universe)
reg = RegressionAnalyzer(traj_result, target_values=rmsd)
top_functional = reg.get_top_interactions(n=50, method="correlation")

# Compare residue pairs (assumes human.pdb and human.prmtop share numbering)
top_names = {name for name, _ in top_functional}
functional_pairs = {
    frozenset((i.endpoint1.number, i.endpoint2.number))
    for i in traj_result.interactions
    if i.to_string() in top_names
}

overlap = conserved_pairs & functional_pairs
print(f"Contacts that are BOTH conserved AND functionally important: {len(overlap)}")
```

## Summary Report

```python
# Get detailed summary
print(kin.summary(min_structures=2))
```

Output:
```
Shared Network Analysis Summary
========================================
Structures analyzed: 3
  - protein1: 145 contacts
  - protein2: 138 contacts
  - protein3: 142 contacts

Conservation threshold: 2 structures
Shared contacts found: 98
  - Present in ≥80% of structures: 72
  - Present in ≥50% of structures: 85

Top 10 most conserved contacts:
  1. MSA(45, 120) - SALT_BRIDGE (3/3 structures)
  2. MSA(50, 115) - HBOND (3/3 structures)
  ...
```

## Best Practices

!!! tip "Structure Selection"
    - Use structures from the same protein family
    - Ensure similar conformational states
    - Include diverse species for evolutionary conservation

!!! tip "Chain Selection"
    ```python
    # Analyze same chain across structures
    kin = KINNetwork.from_structures(
        pdb_files,
        chain="A",  # Must be consistent
    )
    ```

!!! tip "Interpreting Conservation"
    | Conservation | Interpretation |
    |-------------|----------------|
    | 100% | Critical for function/stability |
    | 80-99% | Likely important, some variation allowed |
    | 50-79% | Partially conserved, may be subfamily-specific |
    | <50% | Structure-specific or variable |

## Protein path graphs

Conserved contacts alone do not let a path walk the backbone. To rank residues by betweenness or compute CPL with peptide hops included, project a KIN network onto a topology with [`ProteinPathNetwork`](protein-path-network.md):

```python
from kinship import ProteinPathNetwork

# Contacts are numbered for the structure analyzed from reference.pdb
paths = ProteinPathNetwork.from_kin(kin, topology="reference.pdb", min_conservation=0.8)
ranked = paths.rank_nodes()
print(paths.get_CPL(calculate_path="largest"))
```

On an aligned KIN, `topology` must be one of the structure files the network was built from, or pass `structure="id"` to choose the numbering.

## See Also

- [Protein Path Network](protein-path-network.md) - Contacts plus covalent neighbors
- [Network Operations](network-operations.md) - Set operations on networks
- [Visualization](visualization.md) - Visualize conserved networks
- [PTP Example](../examples/ptp-analysis.md) - Complete conservation analysis
