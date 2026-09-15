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
from kinship.contacts import ContactAnalyzer, InteractionType
from kinship.kin import SharedNetworkAnalyzer

# Define structures to compare
pdb_files = [
    Path("protein1.pdb"),
    Path("protein2.pdb"),
    Path("protein3.pdb"),
]

# Create shared network analyzer
shared_analyzer = SharedNetworkAnalyzer(
    interaction_types=[
        InteractionType.SALT_BRIDGE,
        InteractionType.HBOND,
        InteractionType.HYDROPHOBIC,
        InteractionType.PI_PI,
        InteractionType.CATION_PI,
    ],
    scoring="binary",
)

# Run analysis
result = shared_analyzer.analyze(
    pdb_files=pdb_files,
    min_structures=2,  # Contact in ≥2 structures = "shared"
    chain="A",
    verbose=True,
)

# View summary
print(result.summary())
```

## SharedNetworkAnalyzer

### Configuration

```python
from kinship.kin import SharedNetworkAnalyzer

analyzer = SharedNetworkAnalyzer(
    interaction_types=None,  # All types (or specify list)
    scoring="binary",        # "binary" or "sigmoid"
    muscle_exe="muscle",     # Path to MUSCLE executable
)
```

### Analysis Parameters

```python
result = analyzer.analyze(
    pdb_files=pdb_files,
    min_structures=2,    # Minimum structures for "shared"
    perform_msa=True,    # Use MSA for alignment
    chain="A",           # Chain to analyze
    verbose=True,        # Print progress
)
```

## SharedNetworkResult

### Properties

```python
# Number of structures analyzed
print(f"Structures: {result.n_structures}")

# List of structure names
print(f"Names: {result.structures}")

# Number of shared contacts
print(f"Shared contacts: {result.n_shared}")
```

## Identifying Network Categories

### Conserved Network (100% Conservation)

Contacts present in ALL structures - the core interaction network:

```python
# Get fully conserved contacts
conserved = result.get_highly_conserved(min_fraction=1.0)
print(f"Contacts in ALL {result.n_structures} structures: {len(conserved)}")

for contact in conserved[:5]:
    print(f"  MSA({contact.msa_pos1}, {contact.msa_pos2}) - {contact.get_dominant_type()}")
```

### Highly Conserved (≥80% Conservation)

```python
# Contacts in ≥80% of structures
highly_conserved = result.get_highly_conserved(min_fraction=0.8)
print(f"Highly conserved: {len(highly_conserved)} contacts")

# Get conservation breakdown
for contact in highly_conserved:
    pct = contact.conservation_score * 100
    print(f"  {contact.msa_pos1}-{contact.msa_pos2}: {pct:.0f}% ({contact.n_structures}/{result.n_structures})")
```

### Shared Contacts (≥N Structures)

```python
# All shared contacts (in ≥min_structures)
shared = result.shared_contacts
print(f"Contacts in ≥2 structures: {len(shared)}")

# Filter by conservation threshold
threshold_50 = result.get_highly_conserved(min_fraction=0.5)
print(f"Contacts in ≥50% of structures: {len(threshold_50)}")
```

### Structure-Specific (Unique) Contacts

Contacts present in only ONE structure:

```python
# Find unique contacts for each structure
for structure_name in result.structures:
    contacts = result.all_contacts[structure_name]
    
    # Get contacts unique to this structure
    unique = []
    for interaction in contacts.interactions:
        res1, res2 = interaction.endpoint1.number, interaction.endpoint2.number
        # Check if this contact is NOT in shared contacts
        is_shared = False
        for shared_contact in result.shared_contacts:
            if structure_name in shared_contact.structures:
                pdb_pos = shared_contact.pdb_positions.get(structure_name)
                if pdb_pos and set(pdb_pos) == {res1, res2}:
                    is_shared = True
                    break
        if not is_shared:
            unique.append((res1, res2, interaction.interaction_type.to_string()))
    
    print(f"{structure_name}: {len(unique)} unique contacts")
```

### Missing Contacts

Contacts conserved in other structures but absent from a specific one:

```python
# Find contacts missing from a specific structure
target_structure = "protein3"

missing = []
for contact in result.get_highly_conserved(min_fraction=0.67):  # In 2/3 structures
    if target_structure not in contact.structures:
        missing.append(contact)

print(f"Contacts conserved in others but missing from {target_structure}:")
for contact in missing:
    present_in = ", ".join(contact.structures)
    print(f"  MSA({contact.msa_pos1}, {contact.msa_pos2}) - present in: {present_in}")
```

## Conservation Analysis

### Conservation Score

Each shared contact has a conservation score (0.0 to 1.0):

```python
for contact in result.shared_contacts:
    score = contact.conservation_score
    n = contact.n_structures
    total = result.n_structures
    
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
for contact in result.get_highly_conserved(min_fraction=0.8):
    int_type = contact.get_dominant_type()
    type_counts[int_type] += 1

print("Highly conserved contacts by type:")
for int_type, count in type_counts.most_common():
    print(f"  {int_type}: {count}")
```

## Converting to DataFrame

```python
# Get shared contacts as DataFrame
df = result.to_dataframe()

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
projected = result.project_to_structure("protein1")

for contact in projected[:10]:
    print(f"Residues {contact['res1']}-{contact['res2']}: "
          f"{contact['type']} (conservation: {contact['conservation_score']:.0%})")
```

## Visualization

### Export to PyMOL

```python
# Export conserved contacts (uniform edge width)
result.to_pymol(
    structure="protein1",
    output_path="conserved_contacts.pml",
    mode="conserved",
    min_conservation=0.8,
)

# Export all shared contacts with conservation-weighted edges
result.to_pymol(
    structure="protein1",
    output_path="full_network.pml",
    mode="full",
)
```

**Modes:**

| Mode | Description |
|------|-------------|
| `"conserved"` | Only highly conserved contacts, uniform edge width |
| `"full"` | All shared contacts, edge width proportional to conservation |

### Manual PyMOL Export

```python
from kinship.visualization import (
    export_conserved_network_to_pymol,
    export_full_network_to_pymol,
)

# Export conserved network
export_conserved_network_to_pymol(
    shared_contacts=result.shared_contacts,
    structure="protein1",
    output_path="conserved.pml",
    min_conservation=0.8,
)

# Export full network with conservation weighting
export_full_network_to_pymol(
    shared_contacts=result.shared_contacts,
    structure="protein1",
    output_path="full.pml",
)
```

## MSA-Based Alignment

### How It Works

1. **Sequence Extraction**: Extract sequences from PDB files
2. **MUSCLE Alignment**: Align sequences using MUSCLE
3. **Position Mapping**: Map PDB residue numbers to MSA positions
4. **Contact Mapping**: Compare contacts in MSA space

### Example with Different Numbering

```python
# Structures with different residue numbering
# Protein1: MET1, SER2, ...
# Protein2: MET3, SER4, ...  (offset by 2)
# Protein3: VAL1, SER2, ...  (different N-terminus)

# MSA alignment handles this automatically
result = shared_analyzer.analyze(
    pdb_files=[protein1, protein2, protein3],
    min_structures=2,
    chain="A",
)

# Contacts are compared in MSA-aligned space
for contact in result.get_highly_conserved(0.8):
    print(f"MSA positions: {contact.msa_pos1}-{contact.msa_pos2}")
    print(f"  Structures: {contact.structures}")
    print(f"  PDB positions per structure: {contact.pdb_positions}")
```

## Combined KIN + KIF Analysis

Compare evolutionarily conserved contacts with functionally important ones:

```python
from kinship.contacts import ContactAnalyzer
from kinship.kin import SharedNetworkAnalyzer
from kinship.analysis import RegressionAnalyzer

# KIN: Find conserved contacts across homologs
kin_result = SharedNetworkAnalyzer().analyze(
    pdb_files=["human.pdb", "mouse.pdb", "yeast.pdb"],
    min_structures=2,
)
conserved_contacts = set(
    f"{c.msa_pos1}-{c.msa_pos2}" 
    for c in kin_result.get_highly_conserved(0.8)
)

# KIF: Find functionally important contacts
analyzer = ContactAnalyzer(scoring="sigmoid")
traj_result = analyzer.analyze("human.prmtop", "human_md.dcd")
from kinship.analysis.collective_variables import extract_rmsd
rmsd = extract_rmsd(analyzer.universe)
reg = RegressionAnalyzer(traj_result, target_values=rmsd)
top_functional = reg.get_top_interactions(n=50, method="correlation")

# Compare: Contacts both conserved AND functionally important
functional_names = set(name.split(':')[0] + '-' + name.split(':')[1].split(':')[0] 
                       for name, _ in top_functional)

overlap = conserved_contacts & functional_names
print(f"Contacts that are BOTH conserved AND functionally important: {len(overlap)}")
```

## Summary Report

```python
# Get detailed summary
print(result.summary())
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
    result = shared_analyzer.analyze(
        pdb_files=pdb_files,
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

paths = ProteinPathNetwork.from_kin(kin, topology="reference.pdb", min_conservation=0.8)
ranked = paths.rank_nodes()
print(paths.get_CPL(calculate_path="largest"))
```

## See Also

- [Protein Path Network](protein-path-network.md) - Contacts plus covalent neighbors
- [Network Operations](network-operations.md) - Set operations on networks
- [Visualization](visualization.md) - Visualize conserved networks
- [PTP Example](../examples/ptp-analysis.md) - Complete conservation analysis
