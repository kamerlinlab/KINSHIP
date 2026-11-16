# Protein Path Network

Build a residue graph where a path can walk **non-covalent contacts** and **covalent/peptide neighbors**. Use this when characteristic path length (CPL), shortest paths, betweenness, or degree should see the protein backbone, not only the contact network.

The default KIN/KIF `to_networkx()` graph is unchanged: it remains contact-only.

## What is on the graph

| Piece | Source |
|-------|--------|
| **Nodes** | Every protein residue in a PDB/topology, plus ligands named with `ligands=` (waters omitted) |
| **Contact edges** | Protein–protein interactions (and contacts with named ligands) after a conservation or occupancy threshold |
| **Covalent edges** | Peptide bonds from the topology (C–N distance or existing bonds). Chain breaks are not connected. |

If two residues are both peptide-bonded and in contact, they share **one** undirected edge tagged as both `contact` and `covalent`.

## Build from a structure (occupancy)

```python
from kinship import ProteinPathNetwork

network = ProteinPathNetwork.from_structure(
    "protein.pdb",
    interactions=contact_result,  # ContactResult or list of Interaction
    min_occupancy=0.5,
    exclude_types=("vdw",),  # optional: drop van der Waals contacts
)

graph = network.to_networkx()
print(network.get_CPL(calculate_path="largest"))
print(network.get_shortest_path("SER-10-A", "ASP-80-A"))
```

## Build from KIN (conservation)

```python
from kinship import KINNetwork, ProteinPathNetwork

kin = KINNetwork("family")
kin.add_structure("homolog1", topology="homolog1.pdb")
kin.add_structure("homolog2", topology="homolog2.pdb")

paths = ProteinPathNetwork.from_kin(
    kin,
    topology="homolog1.pdb",
    min_conservation=0.8,
)
```

`from_network(..., score="conservation")` is the same as `from_kin`. `score="occupancy"` keeps contacts whose occupancy (trajectory or scored result) is at least `min_score`.

## Ligand nodes

Ligands are left out unless named. Name them as for `ContactAnalyzer.analyze`:

```python
paths = ProteinPathNetwork.from_structure("complex.pdb", ligands=["GTP", "MG"])
paths = ProteinPathNetwork.from_kin(kin, "homolog1.pdb", ligands=["ATP"])
```

Each named ligand is one node (kind `ligand`), joined by its contacts with
protein residues and with other named ligands. A ligand is a connecting node:

- Shortest paths, betweenness, and communication paths may pass through it.
- It can be a sink or a seed, by node id (`"GTP-179-A"`) or residue name
  (`"GTP"`, which selects every copy).
- It is never ranked. `rank_nodes()` and `communication_profile()` have no
  ligand rows, PyMOL sphere scripts have no ligand spheres, and ranks and role
  cut-offs are computed over protein residues only.
- In `communication_profile()` a ligand is not a source, and random sink sets
  for p-values are drawn from protein residues only, with the same number of
  sinks. A ligand sink touches many residues, but each random set member is
  one residue, so the null sites are smaller than the real one. For p-values,
  consider using the ligand's contact residues as the sinks instead.
- With `add_motion_correlation()`, a ligand moves with the center of its heavy
  atoms.

Contacts with ligands that are not named are left out with a warning.

## Classify and rank residues

```python
classes = paths.classify_nodes()
# isolated | covalent_only | contact_only | both

ranked = paths.rank_nodes(metrics=("degree", "betweenness"))
print(ranked.head())
```

Betweenness is **unweighted** so a peptide hop and a contact hop count equally.

## Focus on residues (shortest paths through seeds)

**Ranking** (`rank_nodes`) uses all-pairs shortest paths that contain the seeds:

- `require="any"`: keep a shortest path if it contains **at least one** seed.
- `require="all"`: keep a shortest path only if **every** seed lies on that same path.

**PyMOL** draws one object per **top-ranked** residue/edge on that union (default `top_n=10`):

- shortest seed-connecting path through each top **degree** node (seeds excluded)
- shortest seed-connecting path through each top **betweenness** node
- shortest seed-connecting path that uses each top **edge-betweenness** edge

Each `path_0001` group contains **every hop of that path**: black dashes for covalent/peptide, type colors for contacts. There is no separate covalent object.

```python
seeds = [11, 19, 109, 130, 144, 145, 175]

ranked = paths.rank_nodes(residues=seeds, require="any")
paths.visualize(
    "seed_shortest_paths.pml",
    residues=seeds,
    require="any",
    top_n=10,
    disable_paths=True,  # enable path_0001 in PyMOL
)
# visualization/seed_shortest_paths_paths_interactions.pml
# visualization/seed_shortest_paths_betweenness_residues.pml
# visualization/seed_shortest_paths_degree_residues.pml
```

## Notes

- Peptide neighbors are taken from the structure, not from consecutive residue numbers. A gap in space with no C–N bond stays a chain break.
- Missing PDB chain IDs are filled the same way as contact analysis (`assign_chain_ids`): unique residue numbers get chain `A`, extra copies of the same number get `B`, `C`, … (homodimers). Segid (`SYSTEM`) is never used as a chain.
- Optional `include_disulfides=True` adds SG–SG cysteine links.
- WatCon water sites are not mixed into this graph.
- Path dashes to a ligand end at its heavy-atom center (`lig_NAME_NUM_CHAIN`).
