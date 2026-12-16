# ProteinPath network (PPN): scores and calculations

This page describes every score that `ProteinPathNetwork` produces, how it is
calculated, and where in the code each step happens. The user guide
([protein-path.md](../user-guide/protein-path.md)) explains how to run the
analysis; this page explains what the numbers are.

**Labels.** Each concept is marked as one of:

- **Standard**: a textbook graph-theory or statistics concept, used as usual.
- **Standard, PPN variant**: a standard concept that PPN changes or restricts
  in a way you need to know to read the numbers.
- **PPN-specific**: defined by PPN; you will not find it under this name, with
  this definition, elsewhere.

**Line numbers** refer to the code as of the `NEW_PPNexcess` branch (after
`null_median` and `excess` were added). They will drift as the code changes;
the function names will not.

**Equations** use LaTeX (`$…$`), which renders on GitHub and in the VS Code
Markdown preview. The MkDocs site has no math extension, so this page is meant
to be read in one of those.

---

## Contents

1. [Glossary](#1-glossary)
2. [Pipeline at a glance](#2-pipeline-at-a-glance)
3. [Building the graph](#3-building-the-graph)
4. [Edge lengths](#4-edge-lengths)
5. [Plain node metrics (no sinks)](#5-plain-node-metrics-no-sinks)
6. [The communication profile (sinks)](#6-the-communication-profile-sinks)
7. [Communication paths](#7-communication-paths)
8. [Pair paths](#8-pair-paths)
9. [PyMOL output](#9-pymol-output)
10. [Standard vs PPN-specific: summary](#10-standard-vs-ppn-specific-summary)
11. [References](#11-references)

---

## 1. Glossary

| Term | Meaning | Status |
|---|---|---|
| **Graph** | A set of **nodes** joined by **edges**. | Standard |
| **Node** | One protein residue (or one named ligand), with id `NAME-NUMBER-CHAIN`, e.g. `LYS-13-A`. | Standard concept; PPN node ids |
| **Edge** | A link between two nodes: a contact, a covalent bond, or both. | Standard |
| **Undirected graph** | Edges have no direction: a contact between A and B works both ways. The PPN residue graph is undirected. | Standard |
| **Directed graph** | Edges have a direction (A → B). PPN only builds directed graphs internally, as DAGs (below). | Standard |
| **Contact edge** | Two residues that form a non-covalent interaction (H-bond, salt bridge, vdW, …) in enough frames. | PPN-specific selection of a standard idea |
| **Covalent edge** | A peptide bond between consecutive residues (C–N bonded or ≤ 2.0 Å), or an optional disulfide (SG–SG ≤ 2.5 Å). | Standard chemistry; PPN cutoffs |
| **Occupancy** $o_{ij}$ | Fraction of trajectory frames in which a contact is present (binary scoring). For a KIN network, the **conservation** (fraction of structures) is used in its place. For a single structure, 1. | Standard (MD analysis) |
| **Edge length** $\ell_{ij}$ | The "distance" of an edge used by shortest paths: $1 - \ln o_{ij}$ (Section 4). Stored as the edge attribute `length`. | PPN-specific |
| **Edge `weight`** | Edge attribute equal to occupancy (a *strength*, not a distance). **No PPN score uses it.** networkx often calls a distance "weight"; in PPN the distance is `length`. | Naming note |
| **Path** | A sequence of nodes, each joined to the next by an edge, with no repeated node. | Standard |
| **Hop / step** | One edge on a path. | Standard |
| **Path length** | Sum of the edge lengths along a path. With `weighted=False`, every edge has length 1 and the path length is the number of hops. | Standard |
| **Shortest path / geodesic** | A path of minimal length between two nodes. There can be several **tied** shortest paths. | Standard |
| **Dijkstra's algorithm** | The standard algorithm that finds shortest-path distances from one source to every node when all edge lengths are positive. | Standard |
| **DAG** (directed acyclic graph) | A directed graph with no cycles: following the arrows never brings you back to where you started. | Standard |
| **Shortest-path DAG** | For one source $s$, the directed graph keeping every edge $u \to v$ that lies on some shortest path from $s$, pointing away from $s$. It encodes *all* tied shortest paths from $s$ at once. | Standard (core of Brandes' algorithm) |
| **Near-optimal DAG** (`tolerance`) | A shortest-path DAG that also keeps steps up to `tolerance` longer than the best step into a node. | PPN-specific |
| **Predecessor** | In a source's DAG, the nodes $u$ with an arrow $u \to v$: the nodes a shortest path can arrive at $v$ from. | Standard |
| **$\sigma$ (path count)** | $\sigma_{s}(v)$: number of shortest paths from $s$ to $v$. $\sigma_{st}(v)$: number of shortest $s$–$t$ paths that pass through $v$. | Standard |
| **Dependency $\delta$** | Brandes' running total of how much of a source's shortest-path traffic passes through a node. | Standard |
| **Degree** | Number of edges on a node. | Standard |
| **Contact degree** | Number of neighbours joined by a contact edge; peptide-only neighbours do not count. | Standard, PPN variant |
| **Betweenness centrality** | Fraction of shortest paths between pairs of nodes that pass through a node (Freeman, 1977). | Standard |
| **Subset (source–target) betweenness** | Betweenness counting only paths from a chosen set of sources to a chosen set of targets (Brandes, 2008). | Standard |
| **Brandes' algorithm** | The standard fast algorithm for betweenness: one DAG per source, then accumulate dependencies backwards from the far end. | Standard |
| **Sink** | A residue (or ligand) the user names as the destination: the functional site. Called $T$ below. | PPN term for "target set" |
| **Source** | Every protein residue that is not a sink, not a ligand, and can reach a sink. | PPN definition |
| **Distance to sinks** $d(v, T)$ | Shortest-path distance from $v$ to the nearest sink. | Standard |
| **Source weight** $w(s)$ | $d(s,T)$ divided by the largest such distance, so distal residues count most. | PPN-specific |
| **`betweenness_st`** | Distance-weighted source→sink betweenness (Section 6.5). | PPN-specific (built on subset betweenness) |
| **Traffic (edge traffic)** | The share of the weighted source→sink shortest paths carried by an edge. | PPN-specific (edge betweenness restricted to the same paths) |
| **Connected component** | The set of nodes reachable from a given node. | Standard |
| **Null model** | A set of randomized versions of the analysis that shows what scores look like by chance. | Standard concept |
| **Random / compact sink sets** | PPN's two null models: sink sets of the same size drawn uniformly, or as a patch of nearest residues. | PPN-specific |
| **Empirical p-value** | Fraction of null samples at least as extreme as the observed value, with a +1 correction. | Standard |
| **`null_median`** | A residue's median `betweenness_st` over the random sink sets: the traffic it would carry to a site elsewhere. | PPN-specific |
| **`excess`** | `betweenness_st − null_median`: the traffic a residue carries because the sinks are *these* residues. | PPN-specific (observed-minus-expected is a standard idea) |
| **Quantile / percentile** | The value below which a given fraction of the data falls. PPN uses pandas' default (linear interpolation). | Standard |
| **Hub / bottleneck** | Roles from Yu et al. (2007): hubs have high degree, bottlenecks high betweenness. | Standard idea, PPN variant (Section 6.9) |
| **Motion correlation** | How strongly two residues move together during the trajectory (Pearson or MI below). | Standard |
| **Pearson cross-correlation (DCCM)** | Normalized dot product of two residues' displacements. | Standard |
| **Mutual information (MI) / generalized correlation** | Gaussian mutual information between two residues' displacements, mapped to $[0,1]$ (Lange & Grubmüller, 2006). | Standard |
| **Coverage** | Share of the total traffic (or edge usage) carried by the paths chosen so far. | PPN-specific |
| **Greedy maximum coverage** | Pick the item adding the most not-yet-covered value, repeat. | Standard algorithm |
| **Via-edge path** | The shortest path from $s$ to $t$ forced through a given edge. | Standard idea from alternative-route planning |

---

## 2. Pipeline at a glance

```
topology ──► protein (and ligand) nodes ──┐
          └► peptide / disulfide edges ───┤
contacts ──► filter by occupancy / type ──┼──► residue graph (to_networkx)
trajectory ─► motion correlation (opt.) ──┘        │  edge length ℓ
                                                   │
         ┌─────────────────────┬───────────────────┼──────────────────────┐
         ▼                     ▼                   ▼                      ▼
   rank_nodes()       communication_profile()  communication_paths()  get_shortest_paths()
   degree,            betweenness_st,          traffic / every_sink /  representative
   betweenness        null_median, excess, p,  distal paths            near-shortest
   (unweighted)       roles                                            pair paths
         └──────────────────────┴──────── visualize() ──────────────────────┘
```

The graph is rebuilt from stored nodes, edges, contacts and the optional
correlation matrix on every call to
[`to_networkx`](../../kinship/protein_path/protein_path_network.py#L413-L428).

---

## 3. Building the graph

### 3.1 Nodes

- **Protein residues**:
  [`protein_nodes_from_universe`](../../kinship/protein_path/topology.py#L123-L135)
  takes every residue matching `protein_selection()` in the topology. The id
  comes from [`residue_node_id`](../../kinship/protein_path/topology.py#L26-L32)
  (`NAME-NUMBER-CHAIN`).
- **Ligands** (only with `ligands=`):
  [`ligand_nodes_from_universe`](../../kinship/protein_path/topology.py#L143-L153)
  adds one node per named ligand residue, with `kind="ligand"`. Ligand nodes
  can lie on paths and can be sinks, but are never sources, never drawn into
  null sink sets, and get no row in any output table
  ([`is_ligand_node`](../../kinship/protein_path/ranking.py#L11-L13)).

### 3.2 Covalent edges

[`covalent_neighbors_from_universe`](../../kinship/protein_path/topology.py#L156-L185)
sorts each chain's residues by number and joins consecutive residues when
[`peptide_bonded`](../../kinship/protein_path/topology.py#L112-L114) is true:
the C atom of residue $i$ is bonded in the topology to the N atom of $i+1$, or
within `PEPTIDE_CN_CUTOFF = 2.0` Å
([constants.py](../../kinship/protein_path/constants.py#L3)). Chain breaks
therefore get no edge. With `include_disulfides=True`,
[`disulfide_bonded`](../../kinship/protein_path/topology.py#L117-L120) also joins
cysteines whose SG atoms are bonded or within 2.5 Å.

Covalent edges get occupancy 1 and length 1
([graph.py:58-68](../../kinship/protein_path/graph.py#L58-L68)).

### 3.3 Contact edges

1. **Filtering.**
   [`filter_protein_contacts`](../../kinship/protein_path/contacts.py#L85-L100),
   called from
   [`from_structure`](../../kinship/protein_path/protein_path_network.py#L231-L237),
   keeps a contact when:
   - its occupancy is at least `min_occupancy`
     ([`score_contacts`](../../kinship/protein_path/contacts.py#L103-L119)),
   - its type is not in `exclude_types`, and
   - it joins two protein residues (no water), or a protein residue and a named
     ligand ([`is_path_contact`](../../kinship/protein_path/contacts.py#L46-L61)).
2. **Occupancy** is read from the `ContactResult`
   ([`get_occupancies`](../../kinship/core/contact_result.py#L180-L188)): with
   binary or sigmoid scoring, the fraction of frames with a score above zero.
   For [`from_kin`](../../kinship/protein_path/protein_path_network.py#L260-L272)
   the KIN conservation (fraction of structures) is used as the occupancy.
3. **Merging.** Several interactions between the same two residues (e.g. an
   H-bond and a vdW contact) become one edge.
   [`_add_contact`](../../kinship/protein_path/graph.py#L94-L126) keeps the
   **largest** occupancy. If the pair is also peptide-bonded, the edge is marked
   both `covalent` and `contact` and its length stays 1.

### 3.4 Edge kinds and node classes

Every edge carries `edge_kind`, a set containing `"covalent"`, `"contact"`, or
both. [`classify_from_kinds`](../../kinship/protein_path/ranking.py#L16-L25) and
[`classify_graph_nodes`](../../kinship/protein_path/ranking.py#L28-L35) give each
node a **class**: `contact_only`, `covalent_only`, `both`, or `isolated`.
**PPN-specific**; this is not a hub/bottleneck role.

---

## 4. Edge lengths

Shortest paths need a length on every edge. PPN wants persistent contacts, and
residues that move together, to be "short".

### 4.1 Occupancy only (default)

[`contact_length`](../../kinship/protein_path/graph.py#L16-L23):

$$
\ell_{ij} = 1 - \ln o_{ij}, \qquad o_{ij} \in [10^{-6}, 1]
$$

| $o_{ij}$ | 1.0 | 0.75 | 0.5 | 0.25 | 0.1 |
|---|---|---|---|---|---|
| $\ell_{ij}$ | 1.00 | 1.29 | 1.69 | 2.39 | 3.30 |

Covalent edges have $\ell = 1$, the same as a contact present in every frame.

**Why this form.** Along a path $P$ with $k$ hops,

$$
L(P) = \sum_{e \in P} (1 - \ln o_e) = k - \ln \prod_{e \in P} o_e .
$$

So a path's length is its hop count plus the negative log of the product of
its occupancies. The shortest path balances few hops against persistent
contacts.

**Status.** Using $-\ln$ of an edge strength as a length is **standard** in
dynamical network analysis (e.g. $-\ln|C_{ij}|$ in Sethi et al., 2009, and
WISP). The `+1` per hop and the use of occupancy are **PPN-specific**. The
`+1` keeps every length at least 1, so a perfect contact still costs one hop.
This lower bound is also what makes `tolerance` safe (Section 6.2).

### 4.2 With motion correlation

After [`add_motion_correlation`](../../kinship/protein_path/protein_path_network.py#L352-L396)
or [`set_motion_correlation`](../../kinship/protein_path/protein_path_network.py#L398-L406),
[`apply_motion_correlation`](../../kinship/protein_path/graph.py#L26-L44) sets:

$$
\ell_{ij} = 1 - \ln\big(o_{ij}\,|C_{ij}|\big)
$$

Here $C_{ij}$ is the Pearson coefficient or the MI generalized correlation.
Covalent edges use $o_{ij} = 1$, so they are also lengthened when the two
residues do not move together. Edges whose residues are missing from the
matrix keep their occupancy-only length. **PPN-specific** combination of
standard ingredients.

### 4.3 Motion correlation matrices

Calculated in [correlation.py](../../kinship/protein_path/correlation.py) from
one atom per residue (Cα by default; a ligand uses the centre of its heavy
atoms):

1. **Superposition**:
   [`superpose_frames`](../../kinship/protein_path/correlation.py#L33-L41)
   removes translation and rotation by fitting every frame to the running
   average structure, 3 times.
2. **Displacements and covariance**
   ([correlation.py:88-89](../../kinship/protein_path/correlation.py#L88-L89)).
   $\Delta\mathbf r_i = \mathbf r_i - \langle \mathbf r_i\rangle$ is the
   displacement from the mean position. $\Sigma$ is the $3N \times 3N$
   covariance matrix of all displacements, averaged over frames.
3. **Pearson** ([`_pearson`](../../kinship/protein_path/correlation.py#L44-L50)),
   **Standard** (DCCM, as in WISP and the Shortest Path Map):

   $$
   C_{ij} = \frac{\langle \Delta\mathbf r_i \cdot \Delta\mathbf r_j \rangle}
   {\sqrt{\langle |\Delta\mathbf r_i|^2\rangle\,\langle |\Delta\mathbf r_j|^2\rangle}}
   \in [-1, 1]
   $$

   Edges use $|C_{ij}|$, so correlated and anticorrelated motion both count.
   Motion along perpendicular directions gives 0.
4. **Generalized correlation**
   ([`_generalized_correlation`](../../kinship/protein_path/correlation.py#L53-L70)),
   **Standard** (Lange & Grubmüller, 2006). Gaussian mutual information from
   the $3\times3$ blocks $\Sigma_i, \Sigma_j$ and the $6\times6$ joint block
   $\Sigma_{ij}$:

   $$
   I_{ij} = \tfrac12\big(\ln\det\Sigma_i + \ln\det\Sigma_j - \ln\det\Sigma_{ij}\big),
   \qquad
   r_{ij} = \sqrt{1 - e^{-2 I_{ij}/3}} \in [0, 1]
   $$

   This counts coupling in any direction. It needs at least 7 frames, and has
   a small positive bias (about $9/(2\,n_\text{frames})$ nats) for residues
   that do not move together.
5. The diagonal is set to 1
   ([correlation.py:94](../../kinship/protein_path/correlation.py#L94)).

### 4.4 `weighted=False`

[`edge_length_getter`](../../kinship/protein_path/communication.py#L66-L70)
returns 1 for every edge, so all scores count hops and ignore occupancy and
correlation.

---

## 5. Plain node metrics (no sinks)

[`rank_nodes`](../../kinship/protein_path/protein_path_network.py#L732-L741) →
[`rank_graph_nodes`](../../kinship/protein_path/ranking.py#L38-L76). These do
not use sinks or edge lengths.

| Column | Definition | Code | Status |
|---|---|---|---|
| `degree` | Number of neighbours over all edges (peptide included) | [ranking.py:53](../../kinship/protein_path/ranking.py#L53) | Standard |
| `betweenness` | networkx betweenness centrality, unweighted (hop counts), normalized | [ranking.py:54-56](../../kinship/protein_path/ranking.py#L54-L56) | Standard |
| `degree_rank`, `betweenness_rank` | Rank, 1 = highest, ties share the lowest rank (`method="min"`) | [ranking.py:71-74](../../kinship/protein_path/ranking.py#L71-L74) | Standard |
| `class` | Edge kinds on the node (Section 3.4) | [ranking.py:52](../../kinship/protein_path/ranking.py#L52) | PPN-specific |

The betweenness here is Freeman's, over **all** node pairs, including pairs
with a ligand node as an endpoint:

$$
c_B(v) = \frac{2}{(n-1)(n-2)} \sum_{\substack{s<t\\ s,t \ne v}} \frac{\sigma_{st}(v)}{\sigma_{st}}
$$

It says how central a residue is in the graph overall. It knows nothing about
any site, and it is a different quantity from `betweenness_st` below.

---

## 6. The communication profile (sinks)

[`ProteinPathNetwork.communication_profile`](../../kinship/protein_path/protein_path_network.py#L430-L489)
→ [`sink_communication_profile`](../../kinship/protein_path/communication.py#L275-L356).
This is the core PPN analysis and the only place roles are assigned.

### 6.1 Sinks and sources

- **Sinks $T$**: resolved by
  [`resolve_residue_nodes`](../../kinship/protein_path/residues.py#L25-L62). A
  bare number matches that residue in every chain; `("A", 13)` matches one
  chain; a ligand name matches every ligand node with that residue name.
- **Sources $S$**: every node with a positive source weight: not a sink, not a
  ligand, and able to reach at least one sink
  ([`source_weights`](../../kinship/protein_path/communication.py#L153-L163)).
- $T_s \subseteq T$: the sinks reachable from source $s$.

### 6.2 Shortest-path DAGs: `_Engine` and `_source_dag`

[`_Engine.__init__`](../../kinship/protein_path/communication.py#L128-L142)
builds an adjacency list and one DAG per node
([`_source_dag`](../../kinship/protein_path/communication.py#L73-L109), stored as
[`_SourceDAG`](../../kinship/protein_path/communication.py#L57-L63)). A DAG
depends only on its source, not on the sinks, so the same DAGs serve the real
sink set and every null sink set. This is why `n_null=100` is affordable.

**Step 1: distances**
([communication.py:81-96](../../kinship/protein_path/communication.py#L81-L96)).
Dijkstra from $s$ gives $d_s(v)$ for every reachable $v$, plus the order in
which nodes were settled, nearest first (`order`).

**Step 2: predecessors and path counts**
([communication.py:98-109](../../kinship/protein_path/communication.py#L98-L109)).
For each $v$, in Dijkstra order:

$$
P_s(v) = \{\,u \in N(v) : d_s(u) + \ell(u,v) \le d_s(v) + \tau + \varepsilon\,\}
$$

$$
\sigma_s(s) = 1, \qquad \sigma_s(v) = \sum_{u \in P_s(v)} \sigma_s(u)
$$

Here $N(v)$ are $v$'s neighbours, $\tau$ is `tolerance` (default 0), and
$\varepsilon = 10^{-9}$ (`TIE_TOLERANCE`) absorbs floating-point error so that
truly tied paths are recognized as ties.

With $\tau = 0$ this is exactly the **standard** shortest-path DAG of Brandes'
algorithm, and $\sigma_s(v)$ counts shortest paths. A small example with unit
lengths:

```
      S
     / \
    A   B        d:     S=0, A=1, B=1, C=2, T=3
     \ /         P(C) = {A, B}
      C          σ(C) = σ(A) + σ(B) = 2   (S→A→C and S→B→C)
      |          σ(T) = σ(C) = 2
      T
```

**`tolerance` (PPN-specific).** With $\tau > 0$, a step into $v$ is also kept
when it is at most $\tau$ longer than the best step into $v$. $\sigma$ then
counts these near-optimal paths. A $k$-step path counted this way is at most
$k\tau$ longer than the shortest. All counted paths share credit equally.

**Why the graph stays acyclic.**
[`_check_tolerance`](../../kinship/protein_path/communication.py#L112-L122)
requires $\tau$ to be below the shortest edge length (1 for PPN, Section 4.1).
Then $u \in P_s(v)$ implies

$$
d_s(u) \le d_s(v) + \tau + \varepsilon - \ell(u,v) < d_s(v),
$$

so every arrow points strictly away from $s$. A cycle would need some arrow to
point back toward $s$, so none can form. This also makes Dijkstra order a valid
processing order: every predecessor is finished before the nodes after it.

### 6.3 Distance to the sinks

[`distance_to_sinks`](../../kinship/protein_path/communication.py#L144-L151),
**Standard**:

$$
d(v, T) = \min_{t \in T} d(v, t)
$$

It is `inf` when no sink is reachable. It is read from each sink's own DAG,
which is valid because the graph is undirected. Output column: `dist_to_sink`.

### 6.4 Source weights

[`source_weights`](../../kinship/protein_path/communication.py#L153-L163),
**PPN-specific**:

$$
w(s) = \frac{d(s,T)}{\max_{v \in S} d(v,T)} \in (0, 1]
$$

$w = 0$ for sinks, ligands, and residues that cannot reach a sink. The
farthest residue gets weight 1, and the residues next to the site get small
weights. This makes long-range (allosteric) routes dominate the score instead
of the many short hops around the site. Output column: `source_weight`.

### 6.5 `betweenness_st`: distance-weighted source→sink betweenness

[`_Engine.betweenness`](../../kinship/protein_path/communication.py#L165-L198).

**Definition:**

$$
B(v) \;=\; \frac{\displaystyle\sum_{s \in S,\, s \ne v} w(s) \sum_{t \in T_s} \frac{\sigma_{st}(v)}{\sigma_{st}}}
{\displaystyle\sum_{s \in S} w(s)\,|T_s|}
$$

$\sigma_{st}$ counts the shortest (or, with `tolerance`, near-optimal) $s$–$t$
paths, and $\sigma_{st}(v)$ those passing through $v$. The denominator $Z$ is
the total weighted number of source–sink pairs, so **$B(v)$ is the weighted
fraction of source→sink geodesics that pass through $v$**, between 0 and 1.

#### Brandes accumulation

[communication.py:183-194](../../kinship/protein_path/communication.py#L183-L194).
This is how $B(v)$ is computed without listing any paths. For one source $s$
it finds, for every node $v$ at once, the fraction of $s$'s shortest paths to
the sinks that pass through $v$, in a single backwards sweep over $s$'s DAG.

**What it computes.** For a fixed source $s$, the target is the
**dependency**:

$$
\delta_s(v) = \sum_{t \in T,\ t \ne v} \frac{\sigma_{st}(v)}{\sigma_{st}}
$$

Each sink $t$ contributes the fraction of shortest $s \to t$ paths that pass
through $v$, so $\delta_s(v)$ is "how many sinks' worth" of $s$'s traffic
flows through $v$. The score is then a weighted sum over sources:

$$
B(v) = \frac{1}{Z}\sum_{s \ne v} w(s)\,\delta_s(v)
$$

The hard part is $\delta_s(v)$. Listing paths is hopeless, because the
number of tied shortest paths can grow exponentially with path length.

**The key identity: credit flowing backwards.** Picture each sink sending
**one unit of credit** back towards the source along the shortest paths.
Wherever the credit reaches a node with several predecessors, it **splits in
proportion to how many shortest paths come through each predecessor**.

That split is the right one because, of the $\sigma_s(x)$ shortest paths from
$s$ to $x$, exactly $\sigma_s(u)$ arrive through predecessor $u$. So the
fraction $\sigma_s(u)/\sigma_s(x)$ of everything passing through $x$ also
passes through $u$ just before it. What passes through $x$ is the credit $x$
originates (1 if $x$ is a sink) plus everything that flowed back into it from
further out, $\delta_s(x)$. That gives the recursion:

$$
\delta_s(v) = \sum_{x\,:\,v \in P_s(x)} \frac{\sigma_s(v)}{\sigma_s(x)}\Big(\mathbb 1[x \in T] + \delta_s(x)\Big)
$$

In words: $v$'s dependency is the sum, over every node $x$ it leads into, of
$v$'s share of everything passing through $x$.

**Why the sweep runs backwards.** $\delta_s(v)$ needs $\delta_s(x)$ to be
finished for every node $x$ that $v$ leads into. Those nodes are all farther
from $s$ than $v$ (Section 6.2), so nodes are processed **from farthest to
nearest**, `reversed(dag.order)`. By the time the sweep reaches a node,
everything downstream of it is done. This is also why the DAG must be
acyclic: with a cycle, no farthest-first order would have every node's
downstream finished first.

**The code, line by line** (inside the loop over sources):

```python
delta = dict.fromkeys(dag.order, 0.0)           # δ_s(v) = 0 for every reachable v
for node in reversed(dag.order):                # node = x, farthest first
    own = 1.0 if node in sink_set else 0.0      # 1[x ∈ T]: credit x originates
    coeff = (delta[node] + own) / dag.sigma[node]   # (1[x∈T] + δ(x)) / σ(x)
    for pred in dag.preds[node]:                # every u with u → x
        share = dag.sigma[pred] * coeff         # σ(u)/σ(x) · (1[x∈T] + δ(x))
        delta[pred] += share                    # pass that credit back to u
        if edge_traffic is not None:            # the same credit crosses edge u→x
            ...edge_traffic[u→x] += weight * share
    if node != source:
        scores[node] += weight * delta[node]    # δ(x) is final now; add w(s)·δ(x)
```

- **`coeff` factors out the division.**
  $(\mathbb 1[x\in T] + \delta(x))/\sigma(x)$ is the same for every
  predecessor, so it is computed once; each predecessor then gets
  $\sigma(u)\cdot$`coeff`.
- **The code pushes; the equation pulls.** The equation has $v$ collecting
  from its successors; the code has each $x$ handing credit to its
  predecessors. The totals are identical.
- **`delta[node]` is final when it is added to `scores`,** because every node
  downstream of it was processed earlier in the sweep.
- **Endpoints.** A sink's own unit (`own`) is passed to its predecessors but
  never added to its own `delta`, so a path's end sink gets no credit for the
  path ending at it. A sink that lies on the way to *another* sink does get
  credit.
- **The source is excluded** (`node != source`,
  [line 193](../../kinship/protein_path/communication.py#L193)). It starts
  every one of its paths, so crediting it would be meaningless.
- **Source weights are a multiplier.** $\delta_s$ is computed unweighted, then
  scaled by $w(s)$ when added to `scores`. After all sources, `scores` is
  divided by $Z = \sum_s w(s)|T_s|$
  ([line 198](../../kinship/protein_path/communication.py#L198)).

**Worked example: the sweep.** A tie, and a second sink lying behind the
first. Unit lengths, source `s`, sinks `t1` and `t2`:

```
      s            d:  s=0  a=1  b=1  c=2  t1=3  t2=4
     / \           σ:  s=1  a=1  b=1  c=2  t1=2  t2=2
    a   b          preds: a←s, b←s, c←{a,b}, t1←c, t2←t1
     \ /
      c
      |
      t1  (sink)
      |
      t2  (sink)
```

*Expected answer, by counting paths directly.* There are 2 shortest paths to
each sink (via `a` or via `b`).

- `a` is on 1 of 2 paths to `t1` and 1 of 2 to `t2`: $\delta(a) = \tfrac12 + \tfrac12 = 1$. Same for `b`.
- `c` is on every path to both sinks: $\delta(c) = 2$.
- `t1` is on every path to `t2`: $\delta(t1) = 1$.
- `t2` is on no path to another sink: $\delta(t2) = 0$.

*The sweep, farthest first:*

| Step | node $x$ | own | $\delta(x)$ | coeff $=(\delta+\text{own})/\sigma$ | passes back | added to score |
|---|---|---|---|---|---|---|
| 1 | t2 | 1 | 0 | $(0+1)/2 = 0.5$ | t1 gets $\sigma(t1)\cdot0.5 = 1$ | 0 |
| 2 | t1 | 1 | 1 | $(1+1)/2 = 1$ | c gets $\sigma(c)\cdot1 = 2$ | 1 |
| 3 | c | 0 | 2 | $2/2 = 1$ | a gets 1, b gets 1 | 2 |
| 4 | b | 0 | 1 | $1/1 = 1$ | s gets 1 | 1 |
| 5 | a | 0 | 1 | $1/1 = 1$ | s gets 1 | 1 |
| 6 | s | — | — | — | — | skipped (source) |

The sweep reproduces the direct count.

- **Step 1:** `t2` sends its unit back. `t1` is the only way in, so `t1`
  takes all of it; that is `t1`'s credit for being on the way to `t2`.
- **Step 2:** `t1` passes back its own unit plus the one it received.
- **Step 3:** `c` splits 50/50 between `a` and `b`, because each feeds one of
  `c`'s two shortest paths.

The amounts passed back are also the edge traffic before normalization: edge
`c→t1` carries 2, both sinks' units.

**Cost.** Each source costs one Dijkstra run plus one sweep that touches every
DAG edge once. All sinks are handled together in that sweep, because they
enter only through `own`. The total is about $O(V \cdot E)$, rather than
something proportional to the number of paths.

#### Status: Standard, PPN variant

- *Standard:* subset betweenness, computed with Brandes' algorithm. Textbook
  all-pairs Brandes (2001) sets `own = 1` for *every* node, because every node
  is a target. Subset betweenness (Brandes, 2008) sets `own = 1` only for
  nodes in $T$; that is the only change to the accumulation. With all
  $w(s)=1$ and unit lengths, PPN's score equals networkx's
  `betweenness_centrality_subset` up to networkx's factor of ½ for undirected
  graphs. This is tested in
  [`test_unit_weights_match_networkx_subset_betweenness`](../../tests/test_protein_path_communication.py#L48-L66).
- *PPN-specific:* the distance-based source weights $w(s)$, the normalization
  by $Z$ into a fraction, the `tolerance` option (with which $\sigma$ counts
  near-optimal paths; the sweep itself is unchanged), and occupancy-based
  lengths.

#### Worked example: from source weights to $B$

Chain `a – b – c – T`, sink `T`, unit lengths; from
[`test_chain_scores_match_hand_computation`](../../tests/test_protein_path_communication.py#L27-L37):

| | a | b | c |
|---|---|---|---|
| $d(\cdot, T)$ | 3 | 2 | 1 |
| $w$ | 1 | 2/3 | 1/3 |

$Z = 1 + 2/3 + 1/3 = 2$. Only source `a`'s path passes through `b`, so
$B(b) = 1/2$. The paths from `a` and from `b` pass through `c`, so
$B(c) = (1 + 2/3)/2 = 5/6$. $B(a) = 0$.

#### Edge traffic

[communication.py:190-197](../../kinship/protein_path/communication.py#L190-L197),
**PPN-specific**. The same accumulation, recorded per edge (the `share`
passed from $x$ back to $u$ in the sweep above):

$$
F(u \to x) = \frac{1}{Z}\sum_s w(s)\,\frac{\sigma_s(u)}{\sigma_s(x)}\Big(\mathbb 1[x\in T] + \delta_s(x)\Big)
$$

Because $\sum_{u \in P_s(x)} \sigma_s(u) = \sigma_s(x)$, the traffic flowing
into a non-sink node equals that node's $B$. Traffic is used only to choose
paths (Section 7).

### 6.6 Null model: random sink sets

[`_null_sink_sets`](../../kinship/protein_path/communication.py#L220-L241).

- **Pool** $U$: every node reachable from the sinks, minus the sinks, minus
  ligands ([line 231](../../kinship/protein_path/communication.py#L231)).
- **`null="random"`**: each set $T'_k$ is $|T|$ residues drawn uniformly from
  $U$ without replacement.
- **`null="compact"`**: pick a random centre $c \in U$; $T'_k$ is the $|T|$
  non-ligand nodes nearest to $c$ by weighted distance, including $c$ itself
  ([`compact_set`](../../kinship/protein_path/communication.py#L200-L206)).
  This is closer to the shape of a real binding site. Because it ranks every
  reachable non-ligand node, a compact set can include some of the real sinks.
- $N$ = `n_null` sets, drawn with `random.Random(seed)`, so a fixed `seed`
  reproduces them. If the pool has fewer than $|T|$ residues, no sets are
  drawn and every null column is NaN.
- **Each null set gets its own source weights**
  ([line 327](../../kinship/protein_path/communication.py#L327)): sources are
  re-weighted by distance to $T'_k$, not to the real site. So $B_k(v)$ answers
  "how much distal-to-site traffic would $v$ carry if the site were $T'_k$?"
- The same $N$ sets are used for every residue.

**Status.** Randomization tests are **standard**. The choice of what to
randomize (the site's location, with sources re-weighted) and the two sampling
schemes are **PPN-specific**.

### 6.7 `null_median` and `excess`

[communication.py:329](../../kinship/protein_path/communication.py#L329) and
[line 348](../../kinship/protein_path/communication.py#L348), **PPN-specific**:

$$
m(v) = \operatorname{median}_{k=1..N} B_k(v), \qquad E(v) = B(v) - m(v)
$$

- **`null_median`** $m(v)$ is the *generic* part of $v$'s score: the traffic
  it would carry to a site of the same size somewhere else.
- **`excess`** $E(v)$ is the *site-specific* part: the extra traffic it carries
  because the sinks are these residues. It is in the same units as $B$
  (fraction of weighted source→sink geodesics), so it measures how large the
  effect is. Multiply by 100 to read it as percentage points of site-bound
  traffic.
- By construction, `betweenness_st = null_median + excess`.
- **Negative excess** means the residue carries *less* traffic to this site
  than to random ones: important in general, but routed away from these sinks.
- **Why the median, not the mean.** Null betweenness is bounded at 0, and many
  residues score 0 for most random sets. A few sets that happen to land next
  to $v$ would pull the mean up; the median ignores them.

| | small `excess` | large `excess` |
|---|---|---|
| **high `null_median`** | Generic conduit: central in the protein, not to this site | Central *and* site-specific |
| **low `null_median`** | Not involved | Site-specific gateway |

Example from
[`test_excess_separates_site_gateway_from_generic_conduit`](../../tests/test_protein_path_communication.py#L140-L155):
on two cliques joined by a bridge `C`, with sink `T` hanging off one clique
through `G`, `C` has `betweenness_st` 0.60 but `null_median` 0.68 (excess
about 0), while `G` has excess 0.85.

**Comparability.** Excess can be compared between sites and between
conditions (apo/holo, mutants) in the same protein, as long as the runs used
the same `null`. `"compact"` is a stricter null than `"random"` and usually
gives smaller excess. Between proteins of very different size, $B$ itself
scales with path length, so compare ranks.

### 6.8 `p`: empirical p-value

[communication.py:330](../../kinship/protein_path/communication.py#L330),
**Standard** (one-sided permutation p-value with the +1 correction; Phipson &
Smyth, 2010):

$$
p(v) = \frac{1 + \#\{k : B_k(v) \ge B(v) - \varepsilon\}}{N + 1}
$$

- It is a **rank count**, computed from the null samples directly, and does
  not use `null_median`. It answers *whether* $B(v)$ stands out, not *by how
  much*.
- The smallest possible value is $1/(N+1)$: with `n_null=100`, about 0.0099.
  Every strong residue shares this floor, and only `excess` tells them apart.
- It is **not corrected for multiple testing**. With ~300 residues tested at
  $\alpha = 0.05$, about 15 false positives are expected by chance.
- With `n_null=0`, `p`, `null_median` and `excess` are all NaN.

> Before the `excess` change the profile also had a `z` column,
> $(B - \bar B_k)/\operatorname{sd}(B_k)$. It was removed: `p` never used it,
> and on the skewed, zero-heavy null distributions it blew up for peripheral
> residues whose null spread is near 0.

### 6.9 Roles: hub and bottleneck

[`_roles`](../../kinship/protein_path/communication.py#L244-L272). With
$q$ = `hub_quantile` (default 0.8) and $Q_q$ the $q$-quantile:

- **hub**: $c(v) \ge Q_q(\{c(u)\})$ and $c(v) > 0$, where $c$ is
  `contact_degree`
  ([`_contact_degree`](../../kinship/protein_path/communication.py#L209-L217))
  and the quantile is taken over every protein residue, sinks included.
- **bottleneck** (with a null model): $p(v) < \alpha$ and $B(v) > 0$.
- **bottleneck** (`n_null=0`): $B(v) \ge Q_q(\{B(u) : u \notin T\})$ and
  $B(v) > 0$.
- **role**: `sink` if $v \in T$; otherwise `hub_bottleneck`, `bottleneck`,
  `hub`, or `other`.

With a null model and any $\alpha \le 0.5$, every bottleneck has positive
excess: $p < 0.5$ means $B(v)$ beats more than half the null samples, so it is
above their median. Excess does not enter the role rule.

**Status: Standard, PPN variant.** The hub/bottleneck split is from Yu et al.
(2007), who used the top 20% of degree and of betweenness. PPN changes three
things:

- degree is contact degree, so the backbone does not make every residue a hub;
- betweenness is the site-directed `betweenness_st`;
- with a null model, a bottleneck is defined by significance instead of a
  percentile.

### 6.10 Output columns

One row per protein residue (ligand rows are dropped at
[line 352](../../kinship/protein_path/communication.py#L352)), sorted by
`betweenness_st` then `contact_degree`
([lines 354-356](../../kinship/protein_path/communication.py#L354-L356)).

| Column | Definition | Code |
|---|---|---|
| `node_id` | `NAME-NUMBER-CHAIN` | [topology.py:26](../../kinship/protein_path/topology.py#L26-L32) |
| `class` | Edge kinds on the node | [ranking.py:28](../../kinship/protein_path/ranking.py#L28-L35) |
| `degree` | All neighbours | [communication.py:336](../../kinship/protein_path/communication.py#L336) |
| `contact_degree` | Neighbours via contact edges | [communication.py:209](../../kinship/protein_path/communication.py#L209-L217) |
| `dist_to_sink` | $d(v,T)$ | [communication.py:144](../../kinship/protein_path/communication.py#L144-L151) |
| `source_weight` | $w(v)$ | [communication.py:153](../../kinship/protein_path/communication.py#L153-L163) |
| `betweenness_st` | $B(v)$ | [communication.py:165](../../kinship/protein_path/communication.py#L165-L198) |
| `null_median` | $m(v)$ | [communication.py:329](../../kinship/protein_path/communication.py#L329) |
| `excess` | $B(v) - m(v)$ | [communication.py:348](../../kinship/protein_path/communication.py#L348) |
| `p` | Empirical p-value | [communication.py:330](../../kinship/protein_path/communication.py#L330) |
| `role` | Hub/bottleneck/sink/other | [communication.py:244](../../kinship/protein_path/communication.py#L244-L272) |

---

## 7. Communication paths

[`communication_paths`](../../kinship/protein_path/protein_path_network.py#L530-L554)
→ [`_communication_paths`](../../kinship/protein_path/protein_path_network.py#L557-L566).
All modes return real shortest (or near-optimal) source→sink paths taken from
the DAGs in Section 6.2.

### 7.1 `path_mode="traffic"` (default)

[`traffic_paths`](../../kinship/protein_path/communication.py#L385-L431),
**PPN-specific** (built from standard parts).

1. **Edge traffic** $F$ is computed as in Section 6.5.
2. **Candidates**
   ([`_traffic_candidates`](../../kinship/protein_path/communication.py#L359-L382)):
   for every source with $w(s) > 0$ and every sink it reaches, the path in
   $s$'s DAG with the largest total traffic. This is found by dynamic
   programming over the DAG (a standard maximum-weight path in a DAG):

   $$
   \text{best}_s(x) = \max_{u \in P_s(x)} \big[\text{best}_s(u) + F(u,x)\big]
   $$

   Ties go to the higher node id.
3. **Selection**
   ([`pick_by_coverage`](../../kinship/protein_path/representative.py#L35-L79)),
   a **standard** greedy maximum-coverage step. Repeatedly take the candidate
   whose not-yet-covered edges carry the most traffic. Stop after `top_n`
   paths or when no candidate adds anything.
4. **Coverage**, the label "covers X%":

   $$
   \text{coverage} = \frac{\sum_{e \in \text{covered}} F(e)}{\sum_{e} F(e)}
   $$

   This is a share of total *edge traffic*, not a share of paths.

### 7.2 `path_mode="every_sink"`

As `"traffic"`, but first every reachable sink gets its best path, in
decreasing order of the traffic on edges touching it
([communication.py:419-425](../../kinship/protein_path/communication.py#L419-L425)).
There are then at least as many paths as sinks.

### 7.3 `path_mode="distal"`

[`distal_paths`](../../kinship/protein_path/communication.py#L434-L487),
**PPN-specific**. Take the `top_n` residues with the largest $d(v,T)$. From
each, one path to its nearest sink: starting at the sink, step back through
the predecessor with the highest `betweenness_st` (then node id) until
reaching the source. Duplicate paths are skipped. A sink nearest to none of
these residues gets no path.

---

## 8. Pair paths

[`get_shortest_paths`](../../kinship/protein_path/protein_path_network.py#L491-L528)
→ [`representative_pair_paths`](../../kinship/protein_path/representative.py#L82-L149).
This answers "how do these two residues connect?" and uses no sinks, source
weights, or null model.

1. Dijkstra from $s$ and from $t$
   ([representative.py:114-117](../../kinship/protein_path/representative.py#L114-L117))
   gives $d(s,\cdot)$ and $d(\cdot,t)$. $L^* = d(s,t)$.
2. **Via-edge candidates**
   ([representative.py:121-132](../../kinship/protein_path/representative.py#L121-L132)).
   For each edge $(a,b)$, in each direction, the shortest $s \to a \to b \to t$
   path is a candidate when

   $$
   d(s,a) + \ell(a,b) + d(b,t) \le (1 + \text{within})\,L^*
   $$

   and it visits no node twice. Two Dijkstra runs give every candidate without
   listing every path. **Standard idea** (via-node/via-edge alternatives in
   route planning) **applied by PPN**.
3. **Usage**: $u(e)$ = fraction of candidates that use edge $e$
   ([representative.py:135-136](../../kinship/protein_path/representative.py#L135-L136)).
4. **Selection**: the shortest path first, then greedy coverage of usage, as
   in Section 7.1, up to `n_paths`.

| Column | Definition |
|---|---|
| `path` | Node ids |
| `hops` | Number of edges |
| `length` | $L(P)$ |
| `length_excess` | $L(P)/L^* - 1$: fraction longer than the shortest path |
| `coverage` | Cumulative share of edge usage covered |

`length_excess` is unrelated to the profile's `excess` (betweenness above the
null median, Section 6.7).

---

## 9. PyMOL output

[`visualize`](../../kinship/protein_path/protein_path_network.py#L673-L722)
has three modes:

- **`sinks=`**
  ([`_visualize_communication`](../../kinship/protein_path/protein_path_network.py#L568-L622)):
  - sphere scripts sized by `betweenness_st` and by `contact_degree`;
  - with a null model, a third sized by `excess`, with negative excess drawn
    as 0 ([lines 600-605](../../kinship/protein_path/protein_path_network.py#L600-L605));
  - spheres coloured by role (`ROLE_COLORS`,
    [communication.py:43](../../kinship/protein_path/communication.py#L43-L49));
  - sinks at a fixed size (`SINK_SPHERE_SCALE = 0.6`) and left out of the size
    scale;
  - dashes for the Section 7 paths.
- **`pairs=`**: the Section 8 paths plus a grey "corridor" of every candidate
  edge, thicker where more candidates use it.
- **neither**: spheres sized by `rank_nodes` betweenness and degree, and
  dashes for every contact.

Sphere sizes are a linear rescaling of the score
([`_rescale_scores`](../../kinship/visualization/pymol_export.py#L94-L102)),
so they show relative, not absolute, values.

---

## 10. Standard vs PPN-specific: summary

| Component | Standard part | PPN-specific part |
|---|---|---|
| Residue graph | Nodes and edges, undirected | Contacts filtered by occupancy and type; peptide edges by C–N distance; ligand nodes on paths only |
| Edge length | $-\ln$ of a strength as a length | $+1$ per hop; occupancy, optionally times $\lvert C\rvert$ |
| Motion correlation | Pearson DCCM; Lange–Grubmüller generalized correlation | Applied to covalent edges too |
| `degree`, `betweenness` (`rank_nodes`) | Fully standard (Freeman betweenness, unweighted) | — |
| `contact_degree` | Degree | Contact edges only |
| Shortest-path DAG, $\sigma$ | Brandes (2001) | `tolerance` near-optimal DAG |
| `betweenness_st` | Subset betweenness, Brandes (2008) | Distance-weighted sources; normalized to a fraction |
| Null model | Randomization test | Random or compact sink sets of the same size; sources re-weighted per set |
| `null_median`, `excess` | Observed minus expected | Median baseline per residue; excess in betweenness units |
| `p` | Empirical permutation p-value with +1 | — |
| Roles | Yu et al. (2007) hub/bottleneck | Contact degree; site-directed betweenness; significance-based bottleneck |
| Traffic paths | Max-weight DAG path; greedy max coverage | Candidates and coverage measured in edge traffic |
| Distal paths | — | Whole method |
| Pair paths | Via-edge alternatives; greedy coverage | `within` margin; usage-based coverage |

---

## 11. References

- Brandes, U. (2001). A faster algorithm for betweenness centrality. *J. Math. Sociol.* 25, 163–177.
- Brandes, U. (2008). On variants of shortest-path betweenness centrality and their generic computation. *Soc. Networks* 30, 136–145.
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numer. Math.* 1, 269–271.
- Freeman, L. C. (1977). A set of measures of centrality based on betweenness. *Sociometry* 40, 35–41.
- Lange, O. F. & Grubmüller, H. (2006). Generalized correlation for biomolecular dynamics. *Proteins* 62, 1053–1061.
- Phipson, B. & Smyth, G. K. (2010). Permutation p-values should never be zero. *Stat. Appl. Genet. Mol. Biol.* 9, 39.
- Sethi, A., Eargle, J., Black, A. A. & Luthey-Schulten, Z. (2009). Dynamical networks in tRNA:protein complexes. *PNAS* 106, 6620–6625.
- Van Wart, A. T., Durrant, J., Votapka, L. & Amaro, R. E. (2014). Weighted implementation of suboptimal paths (WISP). *J. Chem. Theory Comput.* 10, 511–517.
- Yu, H., Kim, P. M., Sprecher, E., Trifonov, V. & Gerstein, M. (2007). The importance of bottlenecks in protein networks. *PLoS Comput. Biol.* 3, e59.
