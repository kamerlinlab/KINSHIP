# Water-network analysis (WatCon)

KINSHIP incorporates the reusable numerical analyses from
[WatCon](https://github.com/kamerlinlab/WatCon) using the same
`ContactResult`, `Interaction`, and NetworkX representations as the rest of
the package.

## Individual waters and water sites

Use `water_mode="individual"` when water residue identity is meaningful within
one structure or trajectory. Use `water_mode="clustered"` on a trajectory to
replace transient waters with density-grid sites (`WCL`).

Across static structures, `analyze_spatial_conservation()` / `analyze()` run
**HDBSCAN on all water oxygens together** after superposing later PDBs onto
the first. Trajectory sites are a separate path: `water_mode="clustered"`
builds a density grid (`compute_density_sites`), not HDBSCAN.

```python
from kinship.watcon import WatConNetwork

network = WatConNetwork("hydration")
network.add_structure("form_a", topology="form_a.pdb")
network.add_structure("form_b", topology="form_b.pdb")
result = network.analyze_spatial_conservation()
```

## Network summary

```python
summary = network.summarize_water_network()
print(summary.interaction_counts)
print(summary.component_sizes)
print(summary.graph_density)

hydration = summary.to_dataframe()
```

The summary includes water–water, water–macromolecule, and water–ligand
(waters bonded to a ligand named in `ligands=`) edge counts,
per-residue contact occupancy and simultaneous-water statistics, connected
component sizes, graph density, characteristic path length, degree entropy,
and clustering coefficients.

## What is analyzed

`add_structure` and `add_trajectory` keep every contact by default: protein,
nucleic-acid, and named-ligand contacts with each other and with waters.
`water_contacts_only=True` keeps only contacts that involve a water or water
site.

`active_region` (an MDAnalysis selection, often the ligand) limits the waters
only: just waters within `active_region_radius` of it are analyzed. It never
limits the other contacts.

```python
network.add_structure(
    "site",
    topology="complex.prmtop",
    trajectory="complex.xtc",
    water_mode="clustered",
    ligands=["LIG"],
    active_region="resname LIG",
    active_region_radius=6.0,
    water_contacts_only=False,   # True for water contacts only
)
network.visualize("site.pml")    # Water_Interactions and Solute_Interactions groups
```

Fast trajectory analysis needs per-atom charges (prmtop, tpr, psf, pqr…). For
a topology without them, such as a GROMACS `.gro`, pass `fast=False`: the
detailed path honors `active_region`, `water_mode="clustered"` and the site
options in the same way, finding sites on the aligned trajectory and replacing
each water with the site it sits in. It is slower and scores contacts as
present or absent. A list of trajectory files (several replicate runs) is
read back to back in either mode, including with `n_jobs > 1`.

## Tagging an active region

A selection can be tagged after contacts are computed, without changing them:

```python
network.add_structure(
    "active-site",
    topology="system.pdb",
    tag_selection="protein and around 8 (resid 42)",
)
active_summary = network.summarize_water_network("active_region")
```

## Spatial conservation and commonality

`analyze_spatial_conservation()` superposes each added PDB onto the first
structure (protein CA) before clustering. CA atoms are matched by residue
number when the structures share numbering (the same residue type at 90% of
the shared numbers, as for one protein with point mutations), and otherwise by
sequence alignment, as for homologs numbered differently.

Conserved residue–water edges use the same pairing: a protein residue in an
edge is named by the reference residue it pairs with, so a homolog's residue
on the same aligned position, or a point mutant's residue, shares the edge.
Edge keys stay `("residue", name, number, chain)`, in the reference
structure's numbering. A residue with no partner in the reference is
`("unaligned", structure, name, number, chain)` and never matches another
structure. Ligands and nucleic acids are compared by name, number and chain.
`analyze_spatial_conservation(match_residues=False)` compares protein
residues that way too; so does a network without topologies. Pass `transforms=` to override that, or pre-align the files.

```python
result = network.analyze_spatial_conservation(
    cutoff=1.5,
    min_conservation=0.75,
    local_density_radius=6.0,
)

sites = result.sites_dataframe()
edges = result.edges_dataframe()
commonality = result.commonality_dataframe()
```

Site conservation is the fraction of structures represented at a spatial
site. Edge conservation is calculated only after water endpoints map to those
sites. This avoids treating unrelated waters as conserved merely because they
contact the same residue.

Commonality is the occupied shared-site score divided by the number of shared
sites. With `local_density_radius=None`, every occupied site contributes one.
With a radius, the contribution is divided by the local water count, matching
the density correction used by the original WatCon analysis.

## Two-angle water geometry

Water–macromolecule interactions can be described relative to two fixed
reference coordinates:

```python
geometry = network.classify_water_geometry(
    reference1=[10.0, 2.0, 1.0],
    reference2=[-4.0, 8.0, 3.0],
)

clusters = network.classify_water_geometry(
    reference1=[10.0, 2.0, 1.0],
    reference2=[-4.0, 8.0, 3.0],
    cluster=True,
    method="dbscan",
    eps=10.0,
    min_samples=3,
)
```

The unclustered DataFrame contains residue and water/site identities,
coordinates, residue part, and both angles. Plotting is intentionally left to
the caller.

## Differences from original WatCon

KINSHIP does not port the legacy text input parser, pickle orchestration,
duplicated static/dynamic atom classes, Matplotlib post-processing, Modeller
alignment, or directed hydrogen-bond mode. Existing KINSHIP contact detection,
alignment, serialization, regression, and visualization APIs provide those
shared responsibilities.
