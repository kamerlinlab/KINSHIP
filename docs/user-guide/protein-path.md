# Protein Paths (PPN)

A protein path network (PPN, `ProteinPathNetwork`) finds the residues that carry communication from distal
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

## A site (`sinks`) or residue pairs (`pairs`)

There are two ways to name the residues you care about, and they answer
different questions:

| | `sinks=[...]` | `pairs=[(a, b), ...]` |
|---|---|---|
| Methods | `communication_profile`, `communication_paths`, `visualize(sinks=...)` | `get_shortest_paths(a, b)`, `visualize(pairs=...)` |
| What you name | The destination: the residues, ligands, or other nodes that paths lead **to**, such as an active site, a ligand, or a binding pocket | Two endpoints, each one residue or ligand |
| Where paths start | Every other protein residue, weighted by its distance from the sinks | The first residue of each pair |
| Question | Which residues carry communication from the rest of the protein into this site? | How do these two residues connect? |
| Output | `betweenness_st`, its excess over random sites, p-values, hub/bottleneck roles, and the paths carrying the most traffic | The shortest path and representative alternatives for each pair |

**Sinks are where paths end.** List only the functional site itself, the
residues and ligands that communication arrives at. Do not add residues you
suspect are on the pathway: a sink is never a source, so listing a pathway
residue removes the paths that start there, and it is scored as a sink
instead of a possible bottleneck. Several sinks are fine; see
[Several sinks](#several-sinks) for how they are combined.

**Pairs draw the shortest paths between any residues you choose.** Each pair
is drawn separately, so build the pairs for the comparison you want:

```python
from itertools import combinations, product

network.visualize("within", pairs=combinations([16, 60, 122], 2))       # every pair inside one set
network.visualize("between", pairs=product(["DHA", 99], [348, 415]))     # every residue of one set to every residue of another
network.visualize("one", pairs=[("DHA", 348)])                           # specific pairs
```

Both analyses use the full graph and its edge lengths (occupancy, plus motion
correlation if added). Hub and bottleneck roles come only from
`communication_profile` (and `visualize(sinks=...)`). See
[Paths between residues](#paths-between-residues).

## Paths between residues

To see how two residues connect, ask for the shortest path between them and
representative alternatives:

```python
routes = network.get_shortest_paths("DHA", 348, within=0.1, n_paths=5)
print(routes[["path", "hops", "length", "length_excess", "coverage"]])

network.visualize("routes", pairs=[("DHA", 348), (99, 415)], within=0.1, n_paths=5)
# visualization/routes_pairs_interactions.pml
```

Each residue may be a number, a node id, a `(chain, number)` pair, or a ligand
name, but it must name exactly one node. Path length is the sum of edge
lengths, so occupancy and motion correlation count (`weighted=False` counts
steps).

On a weighted graph the shortest path is almost always unique, and there are
usually hundreds to thousands of paths only slightly longer. Drawing them all
is not practical, so a few are chosen to represent them:

1. **Candidates.** For every edge that fits on a path at most `within` longer
   than the shortest (`within=0.1`: 10% longer), the shortest path through
   that edge. Two Dijkstra searches, one from each residue, find them all.
2. **Selection.** The first path is the shortest. Each next one is the
   candidate that adds the most edge usage not yet covered, where an edge's
   usage is the share of candidates that use it. This favors distinct routes
   over near-copies of one route.
3. **Coverage.** The `coverage` column is the share of all candidate edge
   usage on the paths so far; `length_excess` is how much longer each path is than
   the shortest.

On the TPI dimer, five paths per pair covered 83–100% of the candidates at
`within=0.1`. `within=0` keeps only tied shortest paths.

`visualize(pairs=...)` writes, for each pair, the path groups `pair_01_path_1`
(the shortest) onward and `pair_01_corridor`, gray dashes on every candidate
edge, thicker where more candidates use it. All of them sit directly under
`All_Pair_Paths`. The corridor shows
the whole set of near-shortest routes at once; the paths show representative
members of it. Everything loads hidden; show a pair with
`enable pair_01_*`. A pair with no connecting path is skipped with a warning.
No sphere file is written in this mode.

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
`get_shortest_paths`, and `visualize(sinks=...)` or `visualize(pairs=...)`.
`rank_nodes` counts steps, so neither occupancy nor motion correlation
changes it.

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
the PyMOL roles use the same p-values as the table, and adds a
`site_excess_residues.pml` sphere script sized by `excess`.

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
- **Null model.** Each residue is also scored against `n_null` random sink
  sets of the same size, drawn from the residues connected to the site.
  `null="random"` draws them uniformly; `null="compact"` takes the residues
  nearest to a random center, which is closer to the shape of a real site.
  With `n_null=0` the three columns below are NaN.
- **Baseline and excess.** `null_median` is the residue's median score over
  the random sets: the traffic it would carry to a site somewhere else.
  `excess = betweenness_st - null_median` is the traffic it carries because
  the sinks are these residues. Excess is in the same units as
  `betweenness_st` (fraction of source-to-sink paths), so it measures how
  large the effect is. The median is used rather than the mean because many
  residues score 0 for most random sets and a few nearby sets would pull the
  mean up.
- **Significance.** `p` is the fraction of random sets, counting the observed
  one, in which the residue scores at least `betweenness_st`. It is a rank
  count, not derived from `null_median`, so it says whether the score stands
  out, not by how much. The smallest possible `p` is `1 / (n_null + 1)`, so
  with `n_null=100` every strong residue shares `p ≈ 0.0099`; `excess` still
  tells them apart.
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
| `null_median` | Median `betweenness_st` of the residue over random sink sets (NaN when `n_null=0`) |
| `excess` | `betweenness_st - null_median`; negative when the residue carries less traffic to this site than to random ones (NaN when `n_null=0`) |
| `p` | Fraction of random sink sets, counting the observed one, scoring at least `betweenness_st` (NaN when `n_null=0`) |
| `role` | `hub_bottleneck`, `bottleneck`, `hub`, `sink`, or `other` |

### Reading the profile

`betweenness_st = null_median + excess` splits each score into a part any
site would give the residue and a part specific to these sinks. With a null
model and any `alpha` up to 0.5, a bottleneck (`p < alpha`) always has
positive excess; among residues with the same role, rank by `excess`.

| | Small `excess` | Large `excess` |
|---|---|---|
| **High `null_median`** | Generic conduit: central to communication in the protein, not to this site | Central and site-specific, such as a core residue that also feeds the site |
| **Low `null_median`** | Not involved | Site-specific gateway: unremarkable in general, but channels traffic into this site |

Negative excess marks a residue that carries less traffic to this site than
to random ones: important in general but routed away from these sinks.

What counts as generic depends on the null. Under `null="random"`,
`null_median` is centrality toward scattered residues; under
`null="compact"`, toward a typical site-shaped patch, which is stricter, so
excess is usually smaller. Record the null with the results and compare
excess only between runs that used the same one. Within one protein, excess
can be compared across sites and across conditions such as apo and holo.
Between proteins of very different size, `betweenness_st` itself scales
with path length, so compare ranks rather than raw excess.

`communication_paths(site, top_n=5)` returns source-to-sink shortest paths as
lists of node ids. `path_mode` chooses which:

| `path_mode` | Paths |
|---|---|
| `"traffic"` (default) | The paths carrying the most traffic. Each edge's traffic is its share of the source-to-sink paths behind `betweenness_st`; paths are picked one at a time, each adding the most traffic not yet covered. The labels give the cumulative share covered. A sink that carries little traffic may get no path. |
| `"every_sink"` | As `"traffic"`, but every reachable sink first gets its highest-traffic path, so at least one path ends at each sink (more than `top_n` when there are more sinks). |
| `"distal"` | One path from each of the `top_n` residues farthest from the site to its nearest sink. Among tied paths it follows the residues with the highest `betweenness_st`. Sinks nearest to none of those residues get no path. |

Traffic into a whole site is usually spread over many routes, so coverage
grows slowly: on a 499-residue TPI dimer with six sinks, 10 paths covered 48%
of the traffic, 30 covered 67%, and 100 covered 85%. The coverage in the labels
says how much the drawn paths stand for.

`visualize("site", sinks=...)` writes three PyMOL scripts into
`visualization/`:

| File | Contents |
|---|---|
| `site_communication_interactions.pml` | One group per path, `path_0001` onward, chosen by `path_mode` (see above). The header names the mode and any sink on no drawn path. Paths load hidden; show one with `enable path_0001`. Peptide steps are black dashes and contacts keep their type color. |
| `site_betweenness_st_residues.pml` | Spheres sized by `betweenness_st` |
| `site_contact_degree_residues.pml` | Spheres sized by contact degree |

Spheres are colored by role: hub–bottleneck coral, bottleneck purple, hub
teal, sink black, and other gray. Sinks always have a fixed size and are left
out of the size scale. Each role has a PyMOL selection, such as
`bottleneck_residues` and `sink_residues`. Without `profile=`, `visualize`
computes roles with `n_null=0`.

### Several sinks

A sink set can hold any number of residues and ligands. The score is
computed for the set as a whole, and four details decide what that means:

- **Every source sends paths to every sink**, not only to its nearest one.
  `betweenness_st` sums, over all sources and all sinks they can reach, the
  share of each source→sink shortest path that passes through a residue.
- **A source's weight comes from its nearest sink.** `dist_to_sink` and
  `source_weight` use the closest sink, so a residue next to any sink has a
  small weight, even for its paths to sinks far away.
- **Each sink counts once.** A site listed with four residues draws about
  twice the traffic of a site listed with two, because every source sends
  one share of paths to each sink. A ligand is one sink however many
  residues it touches.
- **The null model uses the same number of sinks.** Random sets (`null="random"`)
  are scattered; `null="compact"` sets are clustered around one center,
  closer to a single site.

For one site (an active site, a ligand pocket), list its residues and
ligands; this is the intended use. When sinks lie in **separate sites**,
such as the two active sites of a homodimer, the profile blends the
communication into each site, and the site with more listed sinks
dominates. On the TPI dimer, the six sinks were DHA plus residues 348, 415,
and 421 in one active site and 99 and 166 in the other. Each sink received
17–21% of the traffic, so the first site, with four sinks, received about
two-thirds. The 15 top-scoring residues shared 8 with a run on the second
site alone and 9 with a run on the first site alone; the two single-site runs
shared only 5. Listing seven residues instead of three at one site changed 6
of the top 15.

So for separate sites:

- Run one profile per site and compare them, or
- List the same number of sinks at each site, if you want one combined
  profile, and use `null="random"`.

Also check that each sink resolves to the node you mean: a bare residue
number matches that residue in **every chain**, so `sinks=[99]` on a
homodimer with chains A and B names two sinks. Use `("A", 99)` or a node id
for one.

`communication_paths` and `visualize(sinks=...)` handle several sinks
according to `path_mode`: `"traffic"` follows the traffic, so a sink with
little traffic may get no path; `"every_sink"` gives each sink at least one
path; `"distal"` draws paths only to the sink nearest each distal residue.
The PyMOL script names any sink that no drawn path reaches.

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
- It can be a sink, by node id (`"GTP-179-A"`) or residue name (`"GTP"`,
  which selects every copy), or one end of a pair (by a name that matches
  one node).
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

A PPN has the graph methods of every KINSHIP network, run on the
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

`visualize("network.pml")` with no `sinks` or `pairs` writes every graph
contact as dashes, plus residue spheres sized by betweenness and by degree.

`visualize` raises a `TypeError` for an option its mode does not use, such as
`pairs=` together with `sinks=`, `within` without `pairs`, or `n_null`
together with `profile=`.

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
