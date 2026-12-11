# Protein paths

`ProteinPathNetwork` finds the residues that carry communication from distal
parts of a protein to a functional site, such as an active site or a ligand
pocket. It joins non-covalent contacts and peptide bonds into one residue
graph, so a path can follow the chain as well as cross through space. You name
the site; every other residue is scored by the share of shortest paths from
distal residues into that site that pass through it, compared with random
sites, and labelled a hub, a bottleneck, or both.

The same graph also gives general measures (characteristic path length,
shortest paths, degree, betweenness) that see the backbone, not only the
contacts. The `to_networkx()` graph of KIN and KIF networks is unchanged and
stays contact-only.

## From a single structure

```python
from kinship.protein_path import ProteinPathNetwork

network = ProteinPathNetwork.from_structure("protein.pdb")

site = [13, 88, 123, 156, 167]       # residue numbers, node ids, or (chain, number)
profile = network.communication_profile(site, n_null=100, seed=0)
print(profile[profile["role"] != "other"].head(10))

for path in network.communication_paths(site, top_n=5):
    print(" -> ".join(path))

network.visualize("site", sinks=site, profile=profile, top_n=10)
```

A bare residue number matches that residue in every chain. Use `("A", 13)` to
pick one chain, or a node id such as `"LYS-13-A"`.

When no contacts are passed, `from_structure` runs
`ContactAnalyzer(scoring="binary").analyze(...)` on the topology (and
trajectory, if given). Extra keyword arguments such as `stride`, `n_jobs`, or
`first_res` go to that analysis. Pass `[]` as the contacts for a graph of
peptide bonds only.

On a single structure every contact has occupancy 1, so every edge has length
1 and the weighted scores count steps. Occupancy only varies the edge lengths
with a trajectory or a KIN network.

## A site (`sinks`) or seeds (`residues`)

There are two ways to name the residues you care about, and they run
different analyses:

| | `sinks=[...]` | `residues=[...]` with `require=` |
|---|---|---|
| Methods | `communication_profile`, `communication_paths`, `visualize(sinks=...)` | `to_networkx`, `rank_nodes`, `classify_nodes`, `focused_interactions`, `visualize(residues=...)` |
| Graph | The full graph | Only the shortest paths through the seeds |
| Edge lengths | Occupancy, plus motion correlation if added | Not used; every step counts 1 |
| Output | `betweenness_st`, p-values, and hub/bottleneck roles | Degree, betweenness, and edge-kind classes on that subgraph |
| Use for | Which residues carry communication into a functional site | How a few residues connect to each other and the rest of the protein |

Hub and bottleneck roles come only from `communication_profile` (and
`visualize(sinks=...)`). For a binding or active site, use `sinks`. See
[Focus on residues](#focus-on-residues-shortest-paths-through-seeds) for
`residues` and `require`.

## What is on the graph

| Piece | Source |
|---|---|
| Nodes | Every protein residue in the topology, plus each ligand named with `ligands=`. Waters and WatCon water sites are not included. |
| Contact edges | Protein–protein contacts (and contacts with named ligands) with occupancy at least `min_occupancy` (default 0), or conservation at least `min_conservation` for a KIN network |
| Covalent edges | Peptide bonds, found as a C–N distance within `peptide_cutoff` (2.0 Å) in the structure, not from consecutive residue numbers. A chain break stays unconnected. `include_disulfides=True` adds cysteine SG–SG links within 2.5 Å. |

When two residues are both peptide-bonded and in contact, they share one
undirected edge tagged as both `contact` and `covalent`. `exclude_types=("vdw",)`
drops van der Waals and generic contacts before the graph is built.

Residues are named `NAME-NUMBER-CHAIN`. Missing chain IDs are assigned as in
every other analysis; see
[Chain IDs and prepped files](../getting-started/preparing-inputs.md#chain-ids-and-prepped-files).

## From a trajectory

On a trajectory, contact occupancy sets the edge lengths. Residue motion
correlation is added to them only when you call `add_motion_correlation` (or
`set_motion_correlation`); passing `trajectory=` to `from_structure` does not
add it. Save the correlation matrix so later runs skip that step.

Edge lengths are read only by `communication_profile`, `communication_paths`,
and `visualize(sinks=...)`. `rank_nodes` and the `residues=` focused graph
count steps, so neither occupancy nor motion correlation changes them.

```python
import pandas as pd
from kinship.protein_path import ProteinPathNetwork

network = ProteinPathNetwork.from_structure(
    "protein.prmtop",
    trajectory="trajectory.dcd",
    stride=10,
    n_jobs=4,
    min_occupancy=0.25,          # keep contacts present in at least 25% of frames
    exclude_types=None,          # ("vdw",) drops van der Waals and generic contacts
)

correlation = network.add_motion_correlation(stride=10, method="pearson")   # or "mi"
correlation.to_csv("correlation.csv")

site = [13, 88, 123, 156, 167]
profile = network.communication_profile(
    site,
    tolerance=0.1,               # also credit near-shortest paths
    n_null=100,
    null="random",               # or "compact" for clustered random sites
    seed=0,
)
profile.to_csv("communication.csv", index=False)
network.visualize("site", sinks=site, profile=profile, tolerance=0.1, top_n=10)
```

A later run can load the saved matrix instead of reading the trajectory again:

```python
network.set_motion_correlation(pd.read_csv("correlation.csv", index_col=0))
```

`set_motion_correlation(None)` goes back to occupancy-only edge lengths.
`add_motion_correlation` tracks one atom per residue (`selection="name CA"`)
and accepts `start`, `stop`, and `stride`. The trajectory defaults to the one
passed to `from_structure`. A network built with `from_kin` or
`from_network`, or from saved contacts without `trajectory=`, needs
`add_motion_correlation(trajectory=...)`.

Pass the same `tolerance` and `weighted` values to `communication_profile`,
`communication_paths`, and `visualize`. Passing `profile=` to `visualize` lets
the PyMOL roles use the same p-values as the table.

### Reusing saved contacts

To reuse contacts you already computed, pass them as the second argument. The
trajectory is then used only for motion correlation.

```python
from kinship import ContactAnalyzer, ContactResult

contacts = ContactAnalyzer(scoring="binary").analyze("protein.prmtop", "trajectory.dcd", n_jobs=4)
contacts.save("contacts.h5")

network = ProteinPathNetwork.from_structure(
    "protein.prmtop",
    ContactResult.load("contacts.h5"),
    trajectory="trajectory.dcd",
    min_occupancy=0.25,
)
```

Use binary scoring for these contacts, so that occupancy is the fraction of
frames with the contact. With sigmoid scoring it is the mean score instead.
Contact options such as `stride` or `n_jobs` raise a `TypeError` when contacts
are passed, since no contacts are computed.

## How the score works

- **Edge lengths.** A contact edge has length `1 - ln(occupancy)` and a
  peptide bond has length 1, as does a peptide bond that is also a contact. A
  path's length is then its number of steps minus the log of the product of
  its occupancies. `weighted=False` counts steps instead.
- **Motion coupling.** After `add_motion_correlation`, every edge has length
  `1 - ln(occupancy * |C_ij|)`. `C_ij` is the Pearson correlation of Cα
  fluctuations after each frame is aligned to the average structure.
  Correlated and anticorrelated motion both count. Peptide bonds use
  occupancy 1, so they are penalized too when the two residues do not move
  together. Edges whose residues are missing from the matrix keep their
  occupancy-only length.
- **Generalized correlation.** With `method="mi"`, `|C_ij|` is replaced by
  `r_ij = sqrt(1 - exp(-2 I_ij / 3))`, where `I_ij` is the Gaussian mutual
  information between the two residues' 3D fluctuations (Lange & Grubmüller,
  2006). Pearson correlation only sees motion along the same direction;
  `r_ij` also counts residues that move together along perpendicular
  directions. It needs at least 7 frames and has a small positive bias, about
  `9 / (2 * frames)` nats, for residues that do not move together.
- **Sources and sinks.** The site residues are the sinks. Every other protein
  residue is a source, weighted by its distance to the nearest sink divided by
  the largest such distance, so distal residues count most.
- **Score.** `betweenness_st` is the weighted fraction of source-to-sink
  shortest paths that pass through a residue. Tied paths share the credit.
  This is shortest-path betweenness restricted to sources and targets
  (Brandes, 2008).
- **Near-optimal paths.** With `tolerance`, a step counts when it is at most
  `tolerance` longer than the best step into the same residue, so a k-step
  path is at most `k * tolerance` longer than the shortest. `tolerance=0.1`
  treats a step as tied when its occupancy (times coupling) is at least
  `e^-0.1 ≈ 0.90` of the best step's. It must be below 1 (the shortest
  possible edge), and it has no effect with `weighted=False`.
- **Significance.** `z` and `p` compare each score with scores for `n_null`
  random sink sets of the same size, drawn from the residues connected to the
  site. `null="random"` draws them uniformly; `null="compact"` takes the
  residues nearest to a random center, which is closer to the shape of a real
  site. The smallest possible `p` is `1 / (n_null + 1)`. With `n_null=0` no
  p-values are computed.
- **Roles.** Following Yu et al. (2007), a hub has contact degree (peptide
  bonds excluded) in the top 20% (`hub_quantile=0.8`). A bottleneck has
  `p < alpha` (default 0.05); with `n_null=0` it is in the top 20% of
  non-sink scores instead. Roles are `hub_bottleneck`, `bottleneck`, `hub`,
  `sink`, and `other`. Only `communication_profile` and
  `visualize(sinks=...)` assign roles; `classify_nodes` and `rank_nodes` do
  not.

## Output

`communication_profile` returns one row per protein residue, sorted by
`betweenness_st`:

| Column | Meaning |
|---|---|
| `node_id` | Residue as `NAME-NUMBER-CHAIN` |
| `class` | Edge types on the residue: `contact_only`, `covalent_only`, `both`, or `isolated` |
| `degree`, `contact_degree` | Number of neighbors, over all edges and over contact edges only |
| `dist_to_sink` | Weighted distance to the nearest sink; `inf` when the site cannot be reached |
| `source_weight` | Weight of the residue as a source, from 0 to 1 |
| `betweenness_st` | Weighted fraction of source-to-sink paths through the residue |
| `z`, `p` | Comparison with random sink sets (NaN when `n_null=0`) |
| `role` | `hub_bottleneck`, `bottleneck`, `hub`, `sink`, or `other` |

`communication_paths(site, top_n=5)` returns one shortest path from each of
the `top_n` most distal residues to its nearest sink, as lists of node ids.
Among tied paths it follows the residues with the highest `betweenness_st`.

`visualize("site", sinks=...)` writes three PyMOL scripts into
`visualization/`:

| File | Contents |
|---|---|
| `site_communication_interactions.pml` | One group per path, `path_0001` onward, from the most distal residues to their nearest sink. Paths load hidden; show one with `enable path_0001`. Peptide steps are black dashes and contacts keep their type color. |
| `site_betweenness_st_residues.pml` | Spheres sized by `betweenness_st` |
| `site_contact_degree_residues.pml` | Spheres sized by contact degree |

Spheres are colored by role: hub–bottleneck coral, bottleneck purple, hub
teal, sink black, and other gray. Sinks always have a fixed size and are left
out of the size scale. Each role has a PyMOL selection, such as
`bottleneck_residues` and `sink_residues`. Without `profile=`, `visualize`
computes roles with `n_null=0`.

### Interpreting the results

Residues next to the site usually score high because every path must enter
through them. Significant residues two or more steps from the site, and
residues that stay significant with `null="compact"`, are the stronger
results. A small `n_null` limits how small `p` can get, so use at least 100
random sets before reading `p < 0.05`.

## From a KIN network

Build the graph from contacts conserved across structures instead of from
occupancy:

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
print(paths.get_CPL(calculate_path="largest"))
```

`min_conservation` defaults to the KIN's `conserved_threshold`. For an aligned
KIN, the conserved contacts are numbered for the structure analyzed from
`topology`; pass `structure=` to name another structure ID.
`from_network(network, topology, score="conservation")` is the same as
`from_kin`. `score="occupancy"` works with KIN or KIF networks and keeps
contacts whose occupancy is at least `min_score`.

## Ligand nodes

Ligands are left out unless named. Name them as for
`ContactAnalyzer.analyze` (see [Ligands](ligands.md)):

```python
gtpase = ProteinPathNetwork.from_structure("complex.pdb", ligands=["GTP", "MG"])
by_ligand = gtpase.communication_profile(sinks=["GTP"], n_null=100, seed=0)   # "GTP" or "GTP-179-A"
print(by_ligand.head())
```

Each named ligand is one node (kind `ligand`), joined by its contacts with
protein residues and with other named ligands. A ligand is a connecting node:

- Shortest paths, betweenness, and communication paths may pass through it.
- It can be a sink or a seed, by node id (`"GTP-179-A"`) or residue name
  (`"GTP"`, which selects every copy).
- It is never ranked. `rank_nodes()` and `communication_profile()` have no
  ligand rows, the PyMOL sphere scripts have no ligand spheres, and ranks and
  role cut-offs are computed over protein residues only. Path dashes to a
  ligand end at its heavy-atom center.
- In `communication_profile()` a ligand is not a source, and random sink sets
  are drawn from protein residues only, with the same number of sinks. A
  ligand sink touches many residues, but each random set member is one
  residue, so the null sites are smaller than the real one. For p-values,
  consider using the ligand's contact residues as the sinks instead.
- With `add_motion_correlation()`, a ligand moves with the center of its heavy
  atoms.

Contacts with ligands that are not named are left out with a warning.

## Graph measures, classes, and ranks

`ProteinPathNetwork` has the graph methods of every KINSHIP network, run on the
graph with peptide bonds:

```python
print(gtpase.get_CPL(calculate_path="largest"))
print(gtpase.get_shortest_path("SER-16-A", "ASP-122-A"))

classes = gtpase.classify_nodes()
# isolated | covalent_only | contact_only | both  (edge kinds, not hub/bottleneck roles)

ranked = gtpase.rank_nodes(metrics=("degree", "betweenness"))
print(ranked.head())
```

`rank_nodes` betweenness is unweighted, so a peptide step and a contact step
count equally. For scores directed at a site on the full graph, use
`communication_profile`. `to_networkx()` returns the graph itself; each edge
has `edge_kind` (`{"contact"}`, `{"covalent"}`, or both), `occupancy`, and
`length`.

`visualize("network.pml")` with no `sinks` or `residues` writes every graph
contact as dashes, plus residue spheres sized by betweenness and by degree.

## Focus on residues (shortest paths through seeds)

To study how a few residues connect to each other and to the rest of the
protein, give them as seeds. `residues=` is passed to the analysis methods,
not to `from_structure`; the graph itself is always the whole structure. The
focused graph is the union of unweighted shortest paths, between every pair
of nodes, that contain the seeds:

- `require="any"` keeps a shortest path if it contains at least one seed.
- `require="all"` keeps a shortest path only if every seed lies on that same
  path.

A seed counts when it is a path's first or last node. So with `"any"`, the
shortest path from a seed to any residue it can reach is kept, and **every
reachable residue stays in the focused graph**; only edges off those shortest
paths are dropped. With `"all"`, the seeds must line up on one shortest path,
which scattered seeds rarely do. For example, on a 172-residue GTPase:

| Seeds | `"any"`: nodes / edges | `"all"`: nodes / edges |
|---|---|---|
| none (full graph) | 172 / 659 | 172 / 659 |
| 1 | 172 / 383 | 172 / 383 |
| 2 | 172 / 500 | 45 / 80 |
| 4 | 172 / 586 | 0 / 0 |
| 6 | 172 / 634 | 0 / 0 |

An empty focused graph gives a warning naming the cause: seeds that match no
residue, or no shortest path through every seed.

| Seeds | Choice |
|---|---|
| One residue | Either; both give every shortest path from that residue |
| Two residues: what connects A and B | `require="all"`, the corridor of shortest paths through both |
| Three or more along a suspected pathway | `require="all"`; if it warns that the graph is empty, the seeds are not on one shortest path |
| Three or more forming a site | Neither narrows the graph. Use `communication_profile(sinks=...)`, or draw paths between seed pairs with `visualize(residues=..., endpoints="seeds")` |

`rank_nodes(residues=...)`, `classify_nodes(residues=...)`,
`to_networkx(residues=...)`, and `focused_interactions(residues=...)` work on
that focused graph.

```python
seeds = [16, 60]

ranked = paths.rank_nodes(residues=seeds, require="all")
paths.visualize(
    "seed_shortest_paths.pml",
    residues=seeds,
    require="all",
    top_n=10,
    disable_paths=True,  # enable path_0001 in PyMOL
)
# visualization/seed_shortest_paths_paths_interactions.pml
# visualization/seed_shortest_paths_betweenness_residues.pml
# visualization/seed_shortest_paths_degree_residues.pml
```

The interactions script draws one group per top-ranked residue or edge on the
focused graph (default `top_n=10`):

- the shortest seed-connecting path through each top-degree residue (seeds
  excluded; `exclude_seeds=False` includes them),
- the shortest seed-connecting path through each top-betweenness residue,
- the shortest seed-connecting path that uses each top edge-betweenness edge.

Each `path_0001` group contains every step of that path: black dashes for
peptide bonds, type colors for contacts. There is no separate covalent object.
To draw paths chosen another way, pass `endpoints="seeds"` (the shortest
paths between pairs of seeds) or `endpoints="any"` (every shortest path that
contains the seeds). With `endpoints`, `n_paths` (default: all), `min_hops`
(default 1), and `maximal_only=True` (drop paths contained in a longer one)
limit how many are drawn; `top_n` and `exclude_seeds` apply only without
`endpoints`.

`visualize` raises a `TypeError` for an option its mode does not use, such as
`residues=` together with `sinks=`, `n_paths` without `endpoints`, or
`n_null` together with `profile=`.

## References

The communication analysis builds on:

- Brandes, U. "On variants of shortest-path betweenness centrality and their
  generic computation." *Social Networks* 30, 136–145 (2008).
- Yu, H., Kim, P. M., Sprecher, E., Trifonov, V., & Gerstein, M. "The
  importance of bottlenecks in protein networks: correlation with gene
  essentiality and expression dynamics." *PLoS Computational Biology* 3, e59
  (2007).
- Lange, O. F., & Grubmüller, H. "Generalized correlation for biomolecular
  dynamics." *Proteins* 62, 1053–1061 (2006).

See the [API reference](../api/protein-path.md) for every option.
