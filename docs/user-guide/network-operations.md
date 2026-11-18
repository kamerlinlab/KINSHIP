# Network Operations

Network operations answer set questions about contacts: which contacts one
structure has and another lacks, which contacts every structure shares, and
what the combined contact list is. They work on contact results and networks
whose structures use the same residue numbering. The same page covers the
graph metrics (shortest paths, characteristic path length, clustering,
entropy) available on every KINSHIP network.

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import subtract_networks

analyzer = ContactAnalyzer()
result_wt = analyzer.analyze("wildtype.pdb")
result_mut = analyzer.analyze("mutant.pdb")

lost = subtract_networks(result_wt, result_mut, name_a="Wildtype", name_b="Mutant")
print(lost.summary())
lost.visualize("lost_in_mutant.pml")
```

## The four operations

| Function | Set | Returns the contacts |
|---|---|---|
| `subtract_networks(a, b)` | A − B | in A and not in B |
| `add_networks(a, b, ...)` | A ∪ B ∪ … | in any network |
| `intersect_networks(a, b, ...)` | A ∩ B ∩ … | in every network |
| `symmetric_difference(a, b)` | A Δ B | in exactly one of the two |

Each accepts a `ContactResult`, a `KINNetwork`, `KIFNetwork`, or
`WatConNetwork`, a list of `Interaction` objects, or a list of
`(res1, res2, type)` tuples. A network contributes the contacts of all its
structures together.

### How contacts are matched

Two contacts are the same when both endpoints have the same residue name,
number, chain, and part (side chain or backbone), and the interaction type is
the same. `match_type=False` drops the type from the comparison, so a hydrogen
bond and a van der Waals contact between the same residue parts match.

A list of `(res1, res2, type)` tuples carries only residue numbers. If any
operand is a tuple list, every operand is compared by residue numbers (and
type) only.

Because residues are compared by number, these functions are for structures
numbered the same way: one protein in different states, frames of one
trajectory, or point mutants with shared numbering (a contact made by the
mutated residue does not match, since its residue name differs). For homologs
or any structures with different numbering, put them in an aligned
`KINNetwork` and use `KINNetwork.subtract`, which matches contacts by MSA
column (see [below](#structures-with-different-numbering)).

!!! warning "Water contacts in add and intersect"
    `subtract_networks` and `symmetric_difference` compare water contacts by
    position (below). `add_networks` and `intersect_networks` compare waters by
    residue number, like any other residue, and water numbers mean nothing
    across structures. To find waters shared by several structures, use
    `WatConNetwork.analyze_spatial_conservation` (see [WatCon](watcon.md)).

### Water contacts in subtraction

In `subtract_networks` and `symmetric_difference`, a water contact in A
matches one in B when the non-water partners match by identity and the
waters lie within `site_cutoff` (default 1.5 Å) of each other. A clustered
water site (`WCL`) and an individual water at the same place therefore
cancel. When both structures have structure files, the second is superposed
onto the first before the distance is measured.

## Subtraction

```python
gained = subtract_networks(result_mut, result_wt, name_a="Mutant", name_b="Wildtype")
print(f"Contacts lost in the mutant: {lost.n_contacts}")
print(f"Contacts gained in the mutant: {gained.n_contacts}")
```

The second argument can be a list of networks. The result holds contacts of
A found in none of them:

```python
result_a = analyzer.analyze("form_a.pdb")
result_b = analyzer.analyze("form_b.pdb")
result_c = analyzer.analyze("form_c.pdb")

unique_to_a = subtract_networks(result_a, [result_b, result_c], name_a="A")
print(unique_to_a.operation)   # A - [2 networks]
```

With a list, the label for B is `[N networks]` unless you pass `name_b`.

## Union and intersection

```python
from kinship.visualization import add_networks, intersect_networks

combined = add_networks(result_a, result_b, result_c, names=["A", "B", "C"])
common = intersect_networks(result_a, result_b, result_c, names=["A", "B", "C"])

print(f"Contacts in any structure: {combined.n_contacts}")
print(f"Contacts in every structure: {common.n_contacts}")
for contact in common.contacts[:10]:
    print(f"  {contact['res1_name']}{contact['res1']}-{contact['res2_name']}{contact['res2']}: {contact['type']}")
```

`names` labels the operation only (`intersection(A, B, C)`); without it the
networks are `net0`, `net1`, and so on. Intersection keeps the record from
the first network.

## Symmetric difference

```python
from kinship.visualization import symmetric_difference

changed = symmetric_difference(result_wt, result_mut, name_a="Wildtype", name_b="Mutant")
for contact in changed.contacts[:10]:
    print(f"  {contact['res1']}-{contact['res2']} ({contact['type']}): {contact['source']} only")
```

Each contact's `source` is the name of the network it came from.

## Tuple lists

```python
contacts_a = [(50, 100, "hbond"), (55, 110, "saltbridge")]
contacts_b = [(50, 100, "hbond"), (60, 120, "hydrophobic")]
print(subtract_networks(contacts_a, contacts_b).contacts)
# [{'res1': 55, 'res2': 110, 'type': 'saltbridge', 'source': 'A'}]
```

Type names are those of `InteractionType`: `hbond`, `saltbridge`,
`hydrophobic`, `pipi`, `cationpi`, `halogenbond`, `metal`, `vdw`, `basepair`,
`basestacking`.

## NetworkOperationResult

Every operation returns a `NetworkOperationResult`.

| Member | What it is |
|---|---|
| `contacts` | List of dicts, one per contact (columns below) |
| `n_contacts` | Number of contacts |
| `operation` | Label, such as `Wildtype - Mutant` or `intersection(A, B, C)` |
| `source_networks` | Names of the input networks |
| `to_dataframe()` | `contacts` as a DataFrame, without the `interaction` column |
| `to_contact_list()` | `[(res1, res2, type), ...]` |
| `summary()` | Text summary with counts by type |
| `visualize(path, color_by_type=True)` | PyMOL dashes for these contacts |

Contact columns:

| Column | Meaning |
|---|---|
| `res1`, `res2` | Residue numbers |
| `res1_name`, `res2_name`, `res1_chain`, `res2_chain` | Residue names and chains (not for tuple lists) |
| `type` | Interaction type |
| `source` | Network the contact came from (subtraction and symmetric difference) |
| `interaction` | The original `Interaction`, with its atoms and water coordinates (not for tuple lists) |

```python
df = lost.to_dataframe()
df.to_csv("lost_in_mutant.csv", index=False)
print(lost.to_contact_list()[:5])
```

`summary()` prints, for example:

```text
Network Operation: Wildtype - Mutant
Source networks: Wildtype, Mutant
Resulting contacts: 220
By type:
  - vdw: 142
  - hbond: 51
  - hydrophobic: 24
  - saltbridge: 2
  - pipi: 1
```

`visualize()` writes one script to the path given (not into a
`visualization/` folder). Load the structure whose residue numbers the
contacts use, then run the script; see [Visualization](visualization.md).

## Structures with different numbering

For homologs, put the structures in an aligned `KINNetwork` and subtract by
MSA column:

```python
from kinship.kin import KINNetwork

kin = KINNetwork.from_structures(["prot1.pdb", "prot2.pdb"], chain="A")
only_in_prot1 = kin.subtract("prot1", "prot2")
only_in_prot1.visualize("only_in_prot1.pml")
```

It returns the same `NetworkOperationResult`, with residue numbers from
`prot1` plus the MSA columns and the distance between the same residues in
`prot2`. See [Shared networks (KIN)](kin.md) for its options (`tolerance`,
`b_distance`) and for `shared_contacts` and `find_conserved_interactions`.

| Use | When |
|---|---|
| `subtract_networks` and the other functions here | Structures with the same numbering |
| `KINNetwork.subtract`, `shared_contacts` | Homologs or any structures aligned by sequence |
| `WatConNetwork.analyze_spatial_conservation` | Water sites shared across structures |

## Graph metrics

Every network (`KINNetwork`, `KIFNetwork`, `WatConNetwork`,
`ProteinPathNetwork`) is an `InteractionNetwork` and can be read as a graph:
residues are nodes and contacts are edges. The graph is the union of the
contacts of every structure in the network.

```python
import MDAnalysis as mda
from kinship.kin import KINNetwork
from kinship.kif import KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

kin = KINNetwork("snapshots")
kin.add_structure("protein1", topology="protein1.pdb")
kin.add_structure("protein2", topology="protein2.pdb")

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe)[::10]
kif = KIFNetwork("md")
kif.add_trajectory("protein.prmtop", "trajectory.dcd", target_values=rmsd, stride=10)

for network in (kin, kif):
    graph = network.to_networkx()
    # Node ids are NAME-NUMBER-CHAIN; look them up by residue number.
    by_number = {int(node.split("-")[1]): node for node in graph.nodes}
    residues = [by_number[number] for number in (10, 25, 40) if number in by_number]

    print(network.name)
    for source, target in zip(residues, residues[1:]):
        path = network.get_shortest_path(source, target)
        print(f"  {source} -> {target}: {len(path) - 1} hops via {path}")
    for node in residues:
        print(f"  {node}: degree {graph.degree(node)}")
    print(f"  CPL: {network.get_CPL():.2f} hops")
    print(f"  Degree entropy: {network.get_entropy():.3f} bits")
```

| Method | Returns |
|---|---|
| `to_networkx()` | NetworkX `Graph`. Edge attributes: `interaction_type`, `distance`, `occupancy`, `weight` (= occupancy), plus the interaction's metadata |
| `get_shortest_path(source, target)` | List of node ids from `source` to `target`, fewest hops |
| `get_CPL(calculate_path="all", exclude_single_points=False)` | Characteristic path length: mean shortest-path length in hops |
| `get_clustering_coefficient()` | `{node: clustering coefficient}` |
| `get_entropy()` | Shannon entropy (bits) of the degree distribution |
| `analyze()` | Dict of counts (`n_interactions`, `n_residues`, `interaction_types`, `mean_frequency`, `connectivity`), plus each network's own results |

Details:

- Node ids are `NAME-NUMBER-CHAIN`, for example `ALA-10-A`. Waters and
  water sites are nodes too (`HOH-...`, `WCL-...`) in a WatCon network.
- Path lengths count hops (edges). They are not weighted by occupancy or
  distance. `get_shortest_path` raises `networkx.NetworkXNoPath` when the two
  residues are in different connected components.
- For a disconnected graph, `get_CPL()` averages the CPL of each connected
  component; `calculate_path="largest"` uses only the largest component, and
  `exclude_single_points=True` skips isolated nodes.
- `get_entropy()` is −Σ p(k) log₂ p(k) over the fraction p(k) of nodes with
  degree k.
- `connectivity` in `analyze()` is the mean number of contacts per residue.
  `KINNetwork.analyze()` adds conserved interactions and the similarity
  matrix, `KIFNetwork.analyze()` adds importance scores, and
  `WatConNetwork.analyze()` adds water counts, graph density, and water
  conservation (see [WatCon](watcon.md#hydration-summaries)).
- `ProteinPathNetwork.to_networkx()` also has peptide-bond edges, so its
  paths can run along the backbone; see [Protein path](protein-path.md) for
  distance-weighted paths and communication scores.

Any NetworkX algorithm runs on the returned graph:

```python
import networkx as nx

graph = kin.to_networkx()
centrality = nx.betweenness_centrality(graph)
for node, value in sorted(centrality.items(), key=lambda item: -item[1])[:5]:
    print(node, round(value, 3))
```

## See also

- [Shared networks (KIN)](kin.md): MSA-based comparison and conservation
- [WatCon](watcon.md): conserved water sites
- [Visualization](visualization.md): loading the PyMOL scripts
- [API: visualization](../api/visualization.md)
