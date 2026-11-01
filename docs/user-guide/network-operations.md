# Network Operations

Perform set-like operations on contact networks to compare, combine, and analyze interaction patterns.

## Overview

KINSHIP provides set operations for contact networks:

| Operation | Symbol | Description |
|-----------|--------|-------------|
| **Subtraction** | A - B | Contacts in A but not in B |
| **Union** | A ∪ B | All contacts from any network |
| **Intersection** | A ∩ B | Contacts common to all networks |
| **Symmetric Difference** | A Δ B | Contacts unique to either network |

## Basic Usage

### Import

```python
from kinship.visualization import (
    subtract_networks,
    add_networks,
    intersect_networks,
    symmetric_difference,
    NetworkOperationResult,
)
```

## Subtraction (A - B)

Find contacts that exist in network A but not in network B.

### Use Cases
- Find structure-specific contacts
- Identify contacts lost upon mutation
- Find contacts unique to one conformational state

### Example

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import subtract_networks

# Analyze two structures
analyzer = ContactAnalyzer(scoring="binary")
result_wt = analyzer.analyze("wildtype.pdb")
result_mut = analyzer.analyze("mutant.pdb")

# Find contacts lost in mutant (in WT but not in mutant)
lost_contacts = subtract_networks(
    result_wt,
    result_mut,
    name_a="Wildtype",
    name_b="Mutant"
)

print(f"Contacts lost in mutant: {lost_contacts.n_contacts}")
print(lost_contacts.summary())

# Find contacts gained in mutant (in mutant but not in WT)
gained_contacts = subtract_networks(
    result_mut,
    result_wt,
    name_a="Mutant",
    name_b="Wildtype"
)

print(f"Contacts gained in mutant: {gained_contacts.n_contacts}")
```

### Subtracting Multiple Networks

```python
# Find contacts unique to A (not in B or C)
unique_to_a = subtract_networks(
    result_a,
    [result_b, result_c],  # List of networks to subtract
    name_a="ProtA",
    name_b="ProtB+ProtC"
)
```

## Union (A ∪ B)

Combine all contacts from multiple networks.

### Use Cases
- Create comprehensive contact list from multiple structures
- Combine contacts from different analysis methods
- Build complete interaction inventory

### Example

```python
from kinship.visualization import add_networks

# Combine contacts from three structures
all_contacts = add_networks(
    result_a,
    result_b,
    result_c,
    names=["StructureA", "StructureB", "StructureC"]
)

print(f"Total unique contacts: {all_contacts.n_contacts}")
print(all_contacts.summary())
```

## Intersection (A ∩ B)

Find contacts that exist in ALL networks.

### Use Cases
- Find conserved contacts across structures
- Identify core interaction network
- Find contacts common to all conformational states

### Example

```python
from kinship.visualization import intersect_networks

# Find contacts common to all three structures
common_contacts = intersect_networks(
    result_a,
    result_b,
    result_c,
    names=["A", "B", "C"]
)

print(f"Contacts in all structures: {common_contacts.n_contacts}")

# Get contact list
for contact in common_contacts.contacts[:10]:
    print(f"  {contact['res1']}-{contact['res2']}: {contact['type']}")
```

## Symmetric Difference (A Δ B)

Find contacts that are in either A or B, but not both.

### Use Cases
- Find all differences between two networks
- Identify contacts that change between states
- Highlight structural differences

### Example

```python
from kinship.visualization import symmetric_difference

# Find all differences between wildtype and mutant
differences = symmetric_difference(
    result_wt,
    result_mut,
    name_a="Wildtype",
    name_b="Mutant"
)

print(f"Total different contacts: {differences.n_contacts}")

# Each contact has a 'source' field indicating which network it came from
for contact in differences.contacts:
    source = contact.get('source', 'unknown')
    print(f"  {contact['res1']}-{contact['res2']} ({contact['type']}): {source} only")
```

## Type Matching

By default, operations consider interaction types when comparing contacts.

```python
# Match by type (default)
# (50, 100, "HBOND") and (50, 100, "VDW") are considered DIFFERENT
result = subtract_networks(a, b, match_type=True)

# Ignore type (compare only residue pairs)
# (50, 100, "HBOND") and (50, 100, "VDW") are considered THE SAME
result = subtract_networks(a, b, match_type=False)
```

## NetworkOperationResult

All operations return a `NetworkOperationResult` object:

### Properties

```python
result = subtract_networks(a, b)

# Number of contacts
print(result.n_contacts)

# List of contacts (dicts)
for contact in result.contacts:
    print(contact)
    # {'res1': 50, 'res2': 100, 'type': 'HBOND', 'source': 'A'}

# Operation performed
print(result.operation)  # "A - B"

# Source network names
print(result.source_networks)  # ["A", "B"]
```

### Methods

```python
# Convert to DataFrame
df = result.to_dataframe()

# Convert to simple tuple list
tuples = result.to_contact_list()
# [(50, 100, 'HBOND'), (55, 110, 'SB'), ...]

# Get text summary
print(result.summary())
```

### Summary Output

```
Network Operation: A - B
Source networks: A, B
Resulting contacts: 45
By type:
  - HBOND: 18
  - HYDROPHOBIC: 12
  - SALT_BRIDGE: 8
  - VDW: 7
```

## Input Formats

Operations accept multiple input formats:

```python
from kinship.contacts import ContactResult

# 1. ContactResult objects (recommended)
result = subtract_networks(contact_result_a, contact_result_b)

# 2. List of tuples (res1, res2, type)
contacts_a = [(50, 100, "HBOND"), (55, 110, "SB")]
contacts_b = [(50, 100, "HBOND"), (60, 120, "HYDROPHOBIC")]
result = subtract_networks(contacts_a, contacts_b)

# 3. Mixed inputs
result = subtract_networks(contact_result, [(50, 100, "HBOND")])
```

## Example: Complete Comparison Workflow

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import (
    subtract_networks,
    add_networks,
    intersect_networks,
)

# Analyze three structures
analyzer = ContactAnalyzer(scoring="binary")
results = {
    "Human": analyzer.analyze("human.pdb"),
    "Mouse": analyzer.analyze("mouse.pdb"),
    "Yeast": analyzer.analyze("yeast.pdb"),
}

# 1. Find conserved contacts (in all three)
conserved = intersect_networks(
    results["Human"],
    results["Mouse"],
    results["Yeast"],
    names=["Human", "Mouse", "Yeast"]
)
print(f"Conserved contacts: {conserved.n_contacts}")

# 2. Find all contacts (union)
all_contacts = add_networks(
    results["Human"],
    results["Mouse"],
    results["Yeast"],
    names=["Human", "Mouse", "Yeast"]
)
print(f"Total contacts: {all_contacts.n_contacts}")

# 3. Find human-specific contacts
human_specific = subtract_networks(
    results["Human"],
    [results["Mouse"], results["Yeast"]],
    name_a="Human",
    name_b="Mouse+Yeast"
)
print(f"Human-specific contacts: {human_specific.n_contacts}")

# 4. Find contacts missing in yeast
missing_in_yeast = subtract_networks(
    intersect_networks(results["Human"], results["Mouse"]),
    results["Yeast"],
    name_a="Human∩Mouse",
    name_b="Yeast"
)
print(f"Mammalian contacts missing in yeast: {missing_in_yeast.n_contacts}")

# Export results
conserved.to_dataframe().to_csv("conserved_contacts.csv")
human_specific.to_dataframe().to_csv("human_specific.csv")
```

## Integration with Shared Network Analysis

For more sophisticated conservation analysis with MSA-based alignment, use an aligned `KINNetwork`:

```python
from kinship.kin import KINNetwork

# MSA-based analysis handles sequence differences
kin = KINNetwork.from_structures(
    ["human.pdb", "mouse.pdb", "yeast.pdb"],
    chain="A",
)

# Get properly aligned contacts present in every structure, in human numbering
conserved = kin.find_conserved_interactions(1.0, structure="human")

# Subtract by MSA column instead of residue number
human_not_yeast = kin.subtract("human", "yeast")
```

!!! note "When to Use What"
    - **Network Operations**: Quick comparison of networks with identical numbering
    - **KINNetwork** (aligned): Cross-species comparison with sequence alignment (`kin.subtract`, `kin.shared_contacts`)

## See Also

- [Shared Network Analysis](shared-network.md) - MSA-based conservation analysis
- [API Reference: Visualization](../api/visualization.md) - Full API documentation
