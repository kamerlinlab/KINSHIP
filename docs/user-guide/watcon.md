# Water Networks (WatCon)

`WatConNetwork` analyzes the waters around a protein, nucleic acid, or ligand.
It answers four questions: which water sites recur across a set of structures
(crystal forms, homologs, mutants); which residues those
conserved waters bridge; how hydrated each residue is; and, on a trajectory,
which water contacts track an observable such as RMSD. It is the
[WatCon](https://github.com/kamerlinlab/WatCon) analysis rebuilt on KINSHIP's
contact detection, so water contacts use the same hydrogen-bond and van der
Waals criteria as protein contacts.

```python
from pathlib import Path
from kinship.watcon import WatConNetwork

watcon = WatConNetwork("hydration")
for pdb in sorted(Path("structures").glob("*.pdb")):
    watcon.add_structure(pdb.stem, topology=str(pdb))

conserved = watcon.find_conserved_water_sites(min_conservation=0.5)
for site_id, site in conserved.items():
    print(site_id, site.center.round(1), f"in {site.occupancy:.0%} of structures")
```

Every structure needs hydrogens on the waters as well as the solute. See
[Preparing your system](../getting-started/preparing-inputs.md) for
hydrogens, chain IDs, ligands (`ligands=`), and water residue names
(`water_names=`).

## Individual waters and water sites

A water appears in a contact in one of two forms:

| Form | Node | Use |
|---|---|---|
| Individual water | The water residue, for example `HOH-301-W` | One structure, or one trajectory where each water keeps its identity |
| Water site | A `WCL` pseudo-residue at a site center, for example `WCL-11398-` | A trajectory, where waters exchange and the place matters more than the molecule |

The default, `water_mode="individual"`, keeps individual waters. On a
trajectory, `water_mode="clustered"` replaces each water with the site it sits in:

1. The trajectory is aligned on the protein CA atoms (onto its first frame).
2. Water oxygens are binned on a grid (`site_grid_spacing`, default 0.5 Å),
   and the density is scaled so that 1 is bulk water for `water_model`
   (default `"TIP3P"`).
3. Local density maxima above `site_density_threshold` (default 1.0) become
   sites. Raise the threshold for fewer, more persistent sites.
4. On each frame, a water within `site_cutoff` (default 1.5 Å) of a site
   center is assigned to it, and its contacts become contacts of the site.
   A water–water contact becomes a site–site contact when the two waters are
   at different sites.

Sites are numbered after the last residue of the system, so a `WCL` number
never collides with a real residue. A contact's score is its occupancy: the
fraction of frames in which any water at that site makes the contact.

Clustered mode writes three files in the working directory (`site_output`,
default stem `water_density`; `None` writes none):

| File | Contents |
|---|---|
| `water_density.dx` | Water density on the grid, in bulk units |
| `water_density.pdb` | One `WCL` pseudo-atom per site, occupancy in the B-factor column |
| `water_density_aligned.pdb` | The first aligned frame. Load this in PyMOL with the site scripts: site centers are in the aligned frame |

Across static structures, `water_mode` is not used. Sites shared by several
structures are found afterwards by
[`analyze_spatial_conservation`](#conserved-water-sites-across-structures).

## Adding structures and trajectories

Each source is added under an id:

- `add_structure(structure_id, topology=...)` for one structure, or
  `add_structure(structure_id, topology=..., trajectory=...)` for a
  trajectory you only want to describe.
- `add_trajectory(topology, trajectory, target_values=...)` for a trajectory
  you want to rank against an observable. It is stored under the id
  `"trajectory"`.

`add_structure` and `add_trajectory` run `ContactAnalyzer.analyze` with
`include_waters=True` and take its options. The water options shared with
contact analysis (`include_waters`, `water_shell_radius`, `water_names`, and
the water-count limit) are described under
[Trajectory analysis](trajectory.md). The ones that matter most here:

| Option | Default | Meaning |
|---|---|---|
| `water_mode` | `"individual"` | `"clustered"` replaces waters with density sites (trajectories) |
| `ligands` | None | Ligands to analyze, as in `ContactAnalyzer.analyze`. Only named ligands get water–ligand contacts |
| `active_region` | None | MDAnalysis selection. Only waters within `active_region_radius` of it are analyzed (trajectories) |
| `active_region_radius` | 8.0 | Radius in Å around `active_region` |
| `active_region_com` | False | Center the sphere on the selection's center of mass in frame 0, fixed for the run, instead of following its atoms |
| `water_contacts_only` | False | Keep only contacts that involve a water or water site |
| `water_shell_radius` | 8.0 | Without an active region: waters within this distance of any solute atom, re-evaluated per frame |
| `site_density_threshold`, `site_grid_spacing`, `site_cutoff`, `water_model`, `site_output` | see above | Clustered-mode site options |
| `tag_selection` | None | `add_structure` only: tag contacts by residue for `selection="active_region"` summaries; changes nothing else |
| `stride`, `n_jobs`, `fast` | | As in `ContactAnalyzer.analyze` |

By default every contact is kept: protein, nucleic-acid, and named-ligand
contacts with each other, as well as every contact with a water. The active
region limits the waters only, never the other contacts. Pass
`water_contacts_only=True` to keep only the water network.

`add_trajectory` also takes `target_values`, one value per analyzed frame
(after `stride`), and prepares the
[importance ranking](#water-importance-along-a-trajectory). With
`target_type="continuous"` (the default) the values are a collective
variable; with `target_type="categorical"` they label each frame with one of
two states. A mismatch in length raises an error.

### Why trajectories need an active region in clustered mode

```python
import MDAnalysis as mda
from kinship.analysis.collective_variables import extract_rmsd

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe)

md = WatConNetwork("p_loop_waters")
md.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    water_mode="clustered",
    active_region="protein and resid 7-13",   # usually the ligand: "resname LIG"
    active_region_radius=8.0,
)
```

In clustered mode the density grid is built from the waters to be analyzed.
Without an active region that is every water in the box: the water shell
does not limit site finding. A solvated protein box usually holds more than
the limit of 8200 waters (`MAX_WATER_MOLECULES`), and the analysis stops
with `RuntimeError: Stopping: 11084 waters would be included...`. An active
region limits the grid, and the waters, to the region you care about, which
is also faster. In individual mode the 8 Å water shell applies, which keeps
far fewer waters for most proteins (the limit is checked on every frame).

`active_region` applies to trajectories only. On a single structure it has
no effect (a warning says so): contacts and the water positions used for
conserved sites both come from the water shell. To focus static structures
on a region, use `water_shell_radius` or `tag_selection`.

A topology without charges, such as a GROMACS `.gro`, needs `fast=False`.
The detailed path honors `active_region`, `water_mode="clustered"`, and the
site options in the same way. It is slower and scores contacts as present or
absent. A list of trajectory files (replicate runs) is read back to back in
either mode, including with `n_jobs > 1`.

## Conserved water sites across structures

After adding the structures, `analyze_spatial_conservation()` finds the
water sites they share:

1. Each structure is superposed onto the **first one added** (protein CA).
   CA atoms are paired by residue number when the structures share numbering
   (the same residue type at 90% of the shared numbers, as for one protein or
   point mutants), and otherwise by sequence alignment, as for homologs.
2. The water oxygens of all structures are pooled and clustered together
   with HDBSCAN. Each cluster is a site.
3. A site's occupancy (its conservation) is the fraction of structures with
   at least one water in it.
4. Each water contact is mapped onto the site whose center is within
   `site_cutoff` (1.5 Å) of the water. Residue–site and site–site edges are
   then counted across structures.

```python
spatial = watcon.analyze_spatial_conservation(min_conservation=0.8)

sites = spatial.sites_dataframe()
print(sites.sort_values("occupancy", ascending=False).head())
print(spatial.edges_dataframe().sort_values("conservation", ascending=False).head())
print(spatial.commonality_dataframe())
```

| Argument | Default | Meaning |
|---|---|---|
| `min_samples` | 10 | Minimum number of waters, pooled over all structures, that form a site |
| `site_cutoff` | 1.5 | Å from a site center within which a water belongs to that site, for edges and commonality |
| `min_conservation` | 0.5 | Fraction of structures an edge must appear in to be listed in `conserved_edges` |
| `local_density_radius` | 6.0 | Density correction for commonality (below); `None` turns it off |
| `match_residues` | True | Name each protein residue in an edge by the reference residue it pairs with |
| `transforms` | None | `{structure: (rotation, translation)}` to use instead of the superposition |
| `coordinates_by_structure` | None | Water coordinates to cluster instead of the stored ones (taken as already in one frame) |

!!! warning "min_samples and the number of structures"
    One structure usually contributes one water to a site, so with the
    default `min_samples=10` a site needs a water in at least 10 structures.
    With fewer structures no site forms and the result is empty, without an
    error. Set `min_samples` to the number of structures that must share a
    water for you to call it a site, for example `min_samples=3` for "at
    least 3 of 4 structures". The `find_conserved_*` shortcuts take it too:
    `watcon.find_conserved_water_sites(min_conservation=0.75, min_samples=3)`.

!!! warning "Snapshots with a full water shell"
    HDBSCAN finds sites when waters sit at discrete places, as ordered
    crystallographic waters do. MD snapshots that keep every water within a
    few Å of the protein fill that shell almost evenly, and the pooled waters
    form a few very large clusters (thousands of waters, radii of tens of Å)
    whose centers mean nothing. Check `site.radius` and
    `site.metadata["size"]` before reading the sites. For MD, use a trajectory
    with `water_mode="clustered"` instead.

```python
for site in spatial.sites.values():
    print(site.site_id, f"radius {site.radius:.1f} A", f"{site.metadata['size']} waters")

loose = watcon.analyze_spatial_conservation(min_samples=5)
print(f"{len(spatial.sites)} sites with min_samples=10, {len(loose.sites)} with min_samples=5")
```

### Results

`analyze_spatial_conservation` returns a `WaterCommonalityResult`:

| Member | Contents |
|---|---|
| `sites` | `{site_id: WaterSite}`: `center` (Å, in the first structure's frame), `occupancy` (fraction of structures), `metadata["structures"]` |
| `site_conservation` | `{site_id: fraction of structures}` |
| `edge_conservation` | `{edge: fraction of structures}` for every residue–site and site–site edge |
| `conserved_edges` | The edges with conservation ≥ `min_conservation` |
| `commonality` | `{structure: commonality}` |
| `sites_dataframe()`, `edges_dataframe()`, `commonality_dataframe()` | The same as DataFrames |
| `to_dict()` | JSON-ready dict |

An edge is a tuple of its two endpoints and the interaction type, for example
`(("residue", "ARG", 123, "A"), ("site", 4), "hbond")`.

Site conservation counts waters at a place. Edge conservation counts a water
at that place making the same contact with the same residue, which is
stronger evidence of a structural water. Two unrelated waters that happen to
contact the same residue in different structures are not counted as
conserved, because they map to different sites.

Commonality scores each structure by how many of the sites it fills: the
number of sites with one of its waters within `site_cutoff`, divided by the
number of sites. With `local_density_radius`, each filled site counts
1 / (number of the structure's waters within that radius), as in the
original WatCon, so a crowded region does not dominate.

The network keeps the latest result: `watcon.commonality_result`,
`watcon.shared_sites` (the same as `spatial.sites`),
`watcon.water_conservation_scores`, and
`watcon.water_conserved_interactions`.

Shortcuts, each of which reruns the analysis. Other keyword options
(`min_samples`, `site_cutoff`, `match_residues`, ...) are passed to
`analyze_spatial_conservation`:

| Method | Returns |
|---|---|
| `find_conserved_water_sites(min_conservation=0.5, **options)` | Sites with occupancy ≥ `min_conservation` |
| `find_conserved_water_interactions(min_conservation=0.5, **options)` | `conserved_edges` |
| `find_conserved_interactions(min_conservation=0.5, **options)` | The same as `find_conserved_water_interactions` |
| `calculate_commonality(**options)` | `commonality` |

### Matching residues between structures

With `match_residues=True` (the default), a protein residue in an edge is
named by the residue of the first structure it pairs with in the
superposition. A homolog's residue at the same aligned position, or a point
mutant's residue, therefore shares the edge. Edge keys use the first
structure's numbering. A residue with no partner in the first structure is
`("unaligned", structure, name, number, chain)` and never matches another
structure. Ligands and nucleic acids are compared by name, number, and chain.

`match_residues=False` compares protein residues by name, number, and chain
too. So does a network built from contacts without topology files.

### Showing conserved sites in PyMOL

`watcon.visualize()` draws the contacts of every structure in one script,
which is not what you want for several structures (see
[PyMOL output](#pymol-output)). To show the conserved sites on the first
structure, write the sites as a PDB and draw that structure's contacts with
waters at those sites:

```python
import numpy as np
from kinship.water.coordinates import export_sites_to_pdb
from kinship.visualization import export_interactions_to_pymol

reference = sorted(Path("structures").glob("*.pdb"))[0]
conserved = watcon.find_conserved_water_sites(min_conservation=0.8)
Path("results").mkdir(exist_ok=True)
export_sites_to_pdb(conserved.values(), "results/conserved_sites.pdb")

centers = np.array([site.center for site in conserved.values()]).reshape(-1, 3)

def at_conserved_site(endpoint):
    if not endpoint.is_water or len(centers) == 0:
        return False
    return np.linalg.norm(centers - np.asarray(endpoint.coordinate), axis=1).min() <= 1.5

contacts = [
    interaction
    for interaction in watcon.results[reference.stem].interactions
    if at_conserved_site(interaction.endpoint1) or at_conserved_site(interaction.endpoint2)
]
export_interactions_to_pymol(contacts, "results/conserved_waters.pml")
```

In PyMOL: `load` the first structure and `results/conserved_sites.pdb`, then
`@results/conserved_waters.pml`. Site centers are in the first structure's
frame, so they sit on it without further alignment.

## Hydration summaries

```python
counts = watcon.get_water_interaction_counts()
print(counts)
# {'water-water': ..., 'water-macromolecule': ..., 'water-ligand': ..., 'non-water': ...}

hydration = watcon.get_per_residue_hydration()
summary = watcon.summarize_water_network()
print(summary.graph_density, summary.characteristic_path_length, summary.entropy)
print(summary.component_sizes[:5])
print(summary.to_dataframe().sort_values("mean_simultaneous_waters", ascending=False).head())
```

`get_water_interaction_counts()` counts edges by kind:

| Kind | Edge |
|---|---|
| `water-water` | Between two waters or sites |
| `water-macromolecule` | A water and a protein or nucleic-acid residue |
| `water-ligand` | A water and a ligand named in `ligands=` |
| `non-water` | Any contact without a water |

`get_per_residue_hydration()` returns, for each residue with a water
contact:

| Key | Meaning |
|---|---|
| `total_contacts` | Number of distinct water contacts of the residue |
| `mean_contact_occupancy` | Mean occupancy of those contacts |
| `frames_hydrated` | Fraction of frames with at least one water contact |
| `mean_simultaneous_waters` | Mean number of water contacts present in a frame |
| `max_simultaneous_waters` | Largest number present in one frame |

The frame-based values need per-frame scores, so they come from the
trajectory when the network has one. For static structures there are no
frames: `frames_hydrated` is the highest occupancy of the residue's water
contacts (1.0), and both simultaneous counts are the number of distinct water
contacts. With several structures, those are pooled over all of them; add
one structure to a network of its own for per-structure counts.

`summarize_water_network()` returns a `WaterAnalysisSummary` with the edge
counts, the per-residue hydration, and graph measures of the water-aware
graph: `graph_density`, `characteristic_path_length` (mean over connected
components, in hops), `entropy` (Shannon entropy of the degree
distribution, bits), `component_sizes` (largest first), and
`clustering_coefficients`. `to_dataframe()` gives the per-residue table and
`to_dict()` the whole summary. `analyze()` returns the base network
statistics plus these, and, when the network has static structures, the
number of conserved sites, commonality, and the number of conserved edges.

The [graph methods](network-operations.md#graph-metrics) of every network
work here too; `to_networkx()` includes waters and sites as nodes, with each
edge's `category` (`water-water`, ...) as an attribute.

### Summaries for part of the system

`tag_selection` marks each water contact by whether its residue is in an
MDAnalysis selection. It changes no contacts. It is an option of
`add_structure` only; `add_trajectory` does not accept it and raises a
`TypeError`. Every summary method takes
`selection="active_region"` (tagged contacts only), `"not_active_region"`,
or `"all"` (default):

```python
site_net = WatConNetwork("active_site")
site_net.add_structure(
    "snapshot",
    topology="protein1.pdb",
    tag_selection="protein and around 8 (resid 10)",
)
print(site_net.get_water_interaction_counts("active_region"))
print(site_net.summarize_water_network("active_region").to_dataframe().head())
```

## Water importance along a trajectory

`calculate_water_importance_scores()` ranks the water contacts of the
trajectory added with `add_trajectory` against its `target_values`, as KIF
does for protein contacts. Only contacts that involve a water or water site
are ranked; use [KIF](kif.md) for the protein contacts.

```python
importance = md.calculate_water_importance_scores(method="mutual_info")
for contact, score in sorted(importance.items(), key=lambda item: -item[1])[:10]:
    print(f"{score:.3f}  {contact}")

print(list(md.get_per_residue_hydration().items())[:3])
```

| Target | `method` | Score |
|---|---|---|
| Continuous | `"mutual_info"` (also `"auto"`, `"mi"`) | Mutual information between each contact's per-frame score and the target |
| Continuous | `"correlation"` | Pearson correlation |
| Two states | `"js_distance"` (also `"auto"`, `"js"`) | Jensen–Shannon distance between the contact's scores in the two states |
| Two states | `"mutual_info"` (also `"mi"`) | Mutual information between the contact's scores and the state |

Keys are contact labels such as
`protein|GLY|10|A|None::water_site|WCL|11398||None::vdw::sc-sc`. The scores
are kept in `md.water_importance_scores`, and `visualize()` then sizes the
water dashes and spheres by them. The analyzer behind the scores is
`md.regression_analyzer` (continuous) or `md.classification_analyzer` (two
states), with the same methods as on the [KIF page](kif.md).

`importance_table(n=None, merge_overlapping=True)` returns the ranked water
contacts as a DataFrame, and `importance_to_csv(path, n=None,
merge_overlapping=True)` writes it. The columns and the merging of
overlapping contacts are those of the
[KIF importance table](kif.md#importance-table): residues, parts, type,
`score`, `member_scores`, the signed `correlation` for a continuous target
(or `occupancy_<state>` for two states), `occupancy`, and the contact key.
Rows are ranked by the absolute score, so with `method="correlation"` waters
that leave and waters that arrive rank together, and the sign is in
`correlation`. Water contacts are hydrogen bonds or metal coordination, and a
residue–water pair rarely has both, so merging seldom changes this table.

```python
md.calculate_water_importance_scores(method="correlation")
md.importance_to_csv("water_top20.csv", n=20)
```

For two states, label every analyzed frame:

```python
labels = ["open"] * 5 + ["closed"] * 5      # one label per analyzed frame
states = WatConNetwork("states")
states.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=labels,
    target_type="categorical",
    water_mode="individual",
    active_region="resid 120",
)
by_state = states.calculate_water_importance_scores()   # Jensen–Shannon distance
```

`target_values` needs one value per analyzed frame: with `stride=10`, take
every tenth value of the observable (`extract_rmsd(universe)[::10]`).
Mutual information needs many frames to be meaningful; on a short
trajectory, treat the ranking as a first look.

## Two-angle water geometry

`classify_water_geometry` describes where each water sits around the residue
it contacts, using two reference points that you choose (for example two CA
atoms that frame a pocket). For each water–residue contact it gives the
angle residue–water–reference 1 and the angle residue–water–reference 2, with
the water at the vertex. Clustering those angle pairs per residue finds the
recurring water positions around it.

```python
import MDAnalysis as mda

first = sorted(Path("structures").glob("*.pdb"))[0]
universe = mda.Universe(str(first))
reference1 = universe.select_atoms("protein and resid 10 and name CA").positions[0]
reference2 = universe.select_atoms("protein and resid 150 and name CA").positions[0]

geometry = watcon.classify_water_geometry(reference1, reference2)
print(geometry[["structure", "residue", "water_id", "angle_1", "angle_2"]].head())

clusters = watcon.classify_water_geometry(
    reference1,
    reference2,
    cluster=True,
    method="dbscan",   # or "hdbscan"
    eps=10.0,          # degrees
    min_samples=3,
)
print(clusters.sort_values("count", ascending=False).head())
```

!!! warning "Coordinates are each structure's own"
    Angles use each structure's coordinates as read, without the
    superposition used for conserved sites. With several structures, the
    reference points are only meaningful if the structures were aligned
    beforehand. Otherwise pass `structure_id=` to analyze one structure.

Geometry columns: `structure`, `frame`, `residue`, `residue_part`,
`water_id`, `angle_1`, `angle_2`, `macromolecule_coordinate`,
`water_coordinate`. Cluster columns: `residue`, `cluster`, `count`,
`frequency` (share of that residue's waters in the cluster),
`angle_1_center`, `angle_2_center`, `representative_index` (row of the
geometry table closest to the center). The last geometry table is kept in
`watcon.geometry_result`. Plotting is left to you.

## Ligands and waters

Name a ligand with `ligands=` and its contacts with waters become
`water-ligand` edges, counted separately in the summaries. On a trajectory,
center the analysis on the ligand with `active_region`, so the waters (and
the density grid in clustered mode) are those around it:

```python
complex_net = WatConNetwork("complex")
complex_net.add_structure(
    "complex",
    topology="complex.prmtop",
    trajectory="complex.xtc",
    water_mode="clustered",
    ligands=["LIG"],
    active_region="resname LIG",
    active_region_radius=6.0,
)
print(complex_net.get_water_interaction_counts())
complex_net.visualize("results/waters.pml")
```

Name the ligand in `ligands=` as well as in `active_region`. Otherwise it
only sets the sphere: its own contacts are left out, and a warning says so.
In clustered mode the ligand is solute, not water. Its water contacts move
onto the sites of those waters, and in the PyMOL script each water–ligand
dash runs to the ligand atom that forms the contact (the donor or acceptor of
a hydrogen bond, or the nearest heavy atom of a van der Waals contact).

`LigandInteractionAnalyzer` and `WatConNetwork` both analyze a
protein–ligand complex, but they measure different things and are run
separately:

| | `LigandInteractionAnalyzer` | `WatConNetwork` with a ligand |
|---|---|---|
| Measures | SAPT0 interaction energy (kcal/mol) from AP-Net | Geometric contacts (hydrogen bonds, van der Waals, ...) |
| Partners of the ligand | Protein residues only | Waters and water sites, and protein residues |
| Waters | Left out | The main subject |
| Trajectory score | Mean energy over sampled frames, absent = 0 | Occupancy: fraction of frames with the contact |
| Speed | AP-Net on each sampled frame (seconds per frame) | Every frame, fast |
| PyMOL output | `result.visualize()`: structure colored by energy | `watcon.visualize()`: contact dashes and site spheres |

For a full picture of a binding site, run both: AP-Net energies for the
direct protein contacts and WatCon for the water network around the ligand.
See [Ligands](ligands.md).

## PyMOL output

```python
paths = md.visualize("results/p_loop.pml")
print(paths)
# [results/visualization/p_loop_watcon_importance_interactions.pml,
#  results/visualization/p_loop_watcon_importance_residues.pml]
```

`visualize(path, min_score=0.0, top_n=None, merge_overlapping=True,
color_by_type=True, ligand_color_by="type")` writes dashes and spheres into
`visualization/` beside `path`. Sizes follow water importance after
`calculate_water_importance_scores()` (file names `*_watcon_importance_*`),
and occupancy otherwise (`*_watcon_occupancy_*`). With importance, protein
and ligand contacts without a water keep their occupancy for the dash width,
and spheres are sized by water contacts only. `min_score` leaves out contacts
below that score.

`top_n` draws only the water contacts in the first `top_n` rows of
[`importance_table()`](#water-importance-along-a-trajectory), with the same
`merge_overlapping`, and calculates importance first if needed. Each contact
of a merged row is its own dash, so the script shows the same contacts as the
table.

```python
md.visualize("results/top_waters.pml", top_n=20)
```

- Water contacts are in the `Water_Interactions` group, with the site
  spheres; protein, nucleic-acid, and ligand contacts with each other are in
  `Solute_Interactions`. Both are in `All_Interactions`. In PyMOL,
  `disable Solute_Interactions` leaves only the water network.
- Clustered water sites are white spheres named `wcl_<id>`, whatever their
  score. Individual waters are drawn on their oxygen.
- For a clustered trajectory, load `water_density_aligned.pdb` (written in
  the working directory) so the site centers sit on the protein.

!!! warning "One structure or trajectory per script"
    `visualize()` draws every contact in the network. With several
    structures, the waters of all of them are drawn on the one structure you
    load, by residue number. Use it on a network with one structure or one
    trajectory, or draw conserved sites as shown
    [above](#showing-conserved-sites-in-pymol).

See [Visualization](visualization.md) for loading scripts and colors.

## Differences from the original WatCon

- **Contact detection** is KINSHIP's, shared with KIN and KIF. Water
  hydrogen bonds use the same donor–hydrogen–acceptor criteria as protein
  hydrogen bonds, and water–ligand, water–nucleic-acid, and solute contacts
  come out of the same analysis.
- **Conserved sites** come from one HDBSCAN run on the waters of all
  structures together, after superposition onto the first structure, not
  from clustering each PDB on its own. Residues are matched across
  structures by number or by sequence alignment (no Modeller).
- **Trajectory sites** come from a density grid (`water_mode="clustered"`),
  not from clustering water coordinates frame by frame.
- **Importance ranking** against a trajectory observable is new, using the
  KIF regression tools.
- Not ported: the text input files, pickle-based orchestration, separate
  static and dynamic atom classes, Matplotlib post-processing, and the
  directed hydrogen-bond mode. Results are KINSHIP `ContactResult`s and
  NetworkX graphs, so saving, regression, network operations, and PyMOL
  output work as for any other network.

## See also

- [Trajectory analysis](trajectory.md): water options of contact analysis
- [Network operations](network-operations.md): subtracting water networks; graph metrics
- [Ligands](ligands.md): AP-Net energies
- [API: WatCon](../api/watcon.md)
