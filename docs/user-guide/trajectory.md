# Trajectory Analysis

Pass a trajectory to `ContactAnalyzer.analyze()` to find the contacts that form
during an MD simulation, how often each is present (occupancy), and its score
on every frame. The per-frame scores are what KIF regression and
classification use, and the occupancies are what KIN and WatCon compare.

```python
from kinship import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("protein.prmtop", "trajectory.dcd", stride=10)

print(f"{result.n_interactions} contacts over {result.n_frames} frames")
stable = result.filter_by_occupancy(min_occupancy=0.5)
print(f"{stable.n_interactions} contacts present in at least half the frames")
```

Every molecule must be whole on every analyzed frame. Distances ignore periodic
images and split molecules are not detected, so a broken trajectory gives
wrong or missing contacts without an error. See
[Preparing your system](../getting-started/preparing-inputs.md#periodic-boundaries).
Everything on [Contact analysis](contacts.md) about choosing interaction types,
the residue range, and working with a `ContactResult` applies here too.

## Fast and detailed analysis

`analyze()` has two trajectory paths:

| | Fast (`fast=True`, default) | Detailed (`fast=False`) |
|---|---|---|
| Topology | Must carry charges: prmtop, parm7, tpr, psf, pqr, or mol2 | Any topology MDAnalysis reads |
| Salt bridges | Residue pairs with opposite charges | Salt-bridge detector |
| Hydrogen bonds | MDAnalysis hydrogen-bond analysis, run once over the trajectory | Hydrogen-bond detector on each frame |
| Hydrophobic | Pairs of hydrophobic residues | Hydrophobic detector |
| π–π, cation–π | The detailed detectors, on candidate pairs | The detailed detectors |
| Base pairing, base stacking | Not available | Detected |
| Everything else in contact | `vdw` | `vdw` (fallback, as for a single structure) |
| `interaction_types` | Only removes π–π and cation–π | Honored for every type |
| Scoring | Binary or sigmoid | Binary only; a sigmoid scorer is ignored with a warning |
| Speed | Fast; vectorized distances | Slower; every residue pair on every sampled frame |

A trajectory that contains nucleic acid always uses the detailed path, with a
warning. A topology without charges (a PDB or GROMACS `.gro`) on the fast path
raises an error that tells you to use a charged topology or `fast=False`.

```python
detailed = analyzer.analyze("protein.prmtop", "trajectory.dcd", fast=False, stride=10)
print(f"Detailed path: {detailed.n_interactions} contacts, scoring {detailed.scoring_type}")
```

The two paths classify contacts differently, so their contact counts and type
labels are not comparable. Analyze every system you plan to compare with the
same path, scorer, and stride.

!!! warning "Fast-path hydrogen-bond acceptors are chosen by charge"
    The fast path takes hydrogen-bond acceptors to be atoms with a partial
    charge below −0.5. Force fields that give the backbone carbonyl oxygen
    exactly −0.50, such as OPLS-AA, therefore lose every backbone hydrogen
    bond on the fast path; those contacts are usually reported as `vdw`.
    AMBER ff14SB (−0.57) and CHARMM36 (−0.51) are not affected. Check with
    `fast=False` on a few frames if your force field is close to −0.5.

Use the fast path for protein trajectories, especially when the scores feed
KIF. Use the detailed path for nucleic acids, for topologies without charges,
when you need `interaction_types` to apply to every type, or when contact
types must match single-structure analyses exactly.

On the fast path a residue pair is scored from its closest heavy atoms on each
frame. With `scoring="sigmoid"`, contacts whose mean score over the frames is
below 0.1 (`MIN_MEAN_CONTACT_SCORE` in `kinship/core/constants.py`) are
dropped. See [Scoring](contacts.md#scoring) for the two scorers, and
[Contacts module](../development/contacts-module.md#fast-trajectory-path) for
how the fast path works.

## Frames, parallel runs, and scratch files

| Option | Default | Effect |
|---|---|---|
| `stride` | 1 | Analyze every Nth frame |
| `n_jobs` | 1 | Worker processes for frames, on both paths; `-1` uses every CPU. Needs topology and trajectory files on disk |
| `scratch_dir` | Current directory | Where each run makes its temporary folder (`kinship-…`) for hit logs and the aligned trajectory of clustered water mode. The folder is removed on success and kept, with its path printed, on failure |
| `verbose` | `True` | Print progress |
| `first_res`, `last_res` | Whole structure | Protein and nucleic-acid residues to analyze; see [Residue range](contacts.md#residue-range) |

Several replicate runs of one system can be passed as a list of trajectory
files. They are read back to back as one trajectory, including with
`n_jobs > 1`:

```python
replicas = analyzer.analyze(
    "protein.prmtop",
    ["run1.dcd", "run2.dcd"],
    stride=10,
    n_jobs=-1,
    verbose=False,
)
print(replicas.n_frames)
```

## Occupancy and per-frame scores

`result.scores` is a DataFrame with one row per analyzed frame and one column
per contact, in the same order as `result.interactions`. Its column names are
the contacts' `interaction_key` values from `to_dataframe()`.

```python
print(result.scores.shape)            # (frames, contacts)
mean_scores = result.scores.mean()    # mean score of each contact
```

Occupancy is the fraction of analyzed frames on which a contact's score is
above 0:

- Binary scoring: the fraction of frames on which the contact is detected.
- Sigmoid scoring: the fraction of frames with any atom pair within the scorer
  `cutoff` (6 Å by default). This is looser than the binary 4.5 Å cutoff, so
  sigmoid occupancies run higher. Use the mean score
  (`result.scores.mean()`) as the measure of contact strength.

Get occupancies from the DataFrame or as a dictionary keyed by the score
column names:

```python
df = result.to_dataframe()
print(df.sort_values("occupancy", ascending=False).head(10))

occupancies = result.get_occupancies()   # {interaction_key: occupancy}
```

!!! warning "`Interaction.occupancy` is not filled in by `analyze()`"
    On a `ContactResult` returned by `analyze()`, each `interaction.occupancy`
    is 1.0. Read occupancies from `to_dataframe()["occupancy"]` or
    `get_occupancies()`. Networks built from the result (`from_result`,
    `add_structure`, `add_trajectory`) set `interaction.occupancy` from the
    scores.

`filter_by_occupancy(min_occupancy)` keeps contacts at or above the given
occupancy, with their score columns.

### Scores of one contact

`get_scores_for_contact()` returns the per-frame scores of the first contact
that matches residue numbers, and optionally residue names and interaction
type. The residue order does not matter. A residue pair often has several
contacts (for example a hydrogen bond and a van der Waals contact through
different parts), so pass `interaction_type` to pick one.

```python
first = result.interactions[0]
a, b = first.endpoint1, first.endpoint2
series = result.get_scores_for_contact(
    res1_name=a.name, res1_num=a.number,
    res2_name=b.name, res2_num=b.number,
    interaction_type=first.interaction_type.to_string(),
)
print(f"{first.to_string()}: mean {series.mean():.2f}, "
      f"present on {(series > 0).sum()} of {len(series)} frames")
```

It returns `None` when no contact matches. To get one contact exactly, index
the scores by its key:

```python
key = first.key.to_token()
same_series = result.scores[key]
```

Plot a contact's score over the trajectory:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(series.to_numpy())
ax.set_xlabel("Analyzed frame")
ax.set_ylabel("Contact score")
ax.set_title(first.to_string())
fig.savefig("contact_timeseries.png", dpi=150)
```

### Comparing two trajectories

To compare occupancies between two systems, analyze both the same way and join
their tables on residue names, numbers, and type:

```python
wt = analyzer.analyze("wt.prmtop", "wt.dcd", stride=10, verbose=False).to_dataframe()
mut = analyzer.analyze("mut.prmtop", "mut.dcd", stride=10, verbose=False).to_dataframe()

columns = ["res1_name", "res1_num", "res2_name", "res2_num", "interaction_type",
           "res1_part", "res2_part"]
both = wt.merge(mut, on=columns, how="outer", suffixes=("_wt", "_mut"))
both[["occupancy_wt", "occupancy_mut"]] = both[["occupancy_wt", "occupancy_mut"]].fillna(0.0)
both["change"] = both["occupancy_mut"] - both["occupancy_wt"]
changed = both[both["change"].abs() > 0.3]
print(changed[columns + ["occupancy_wt", "occupancy_mut", "change"]])
```

This compares residue numbers directly, so it suits systems with the same
numbering (for example a point mutant). For homologs, use
[KIN](kin.md), which matches contacts through a sequence alignment. For
contacts that separate two states statistically, use
[KIF classification](kif.md).

## Waters in trajectories

`include_waters=True` adds contacts between waters and protein, nucleic acid,
or named ligands, and between waters. It works on both paths.

| Option | Default | Effect |
|---|---|---|
| `include_waters` | `False` | Analyze waters |
| `water_shell_radius` | 8.0 | Keep waters within this many Å of any protein, nucleic-acid, or named-ligand atom, re-evaluated on every frame. `None` keeps every water. Ignored when `active_region` limits the waters |
| `water_mode` | `"individual"` | `"individual"`: each water molecule is its own endpoint. `"clustered"`: waters are replaced by density-grid sites |
| `water_contacts_only` | `False` | Skip contacts between non-water residues; keep only contacts that involve a water or water site |
| `water_names` | HOH, WAT, SOL, ... | Residue names treated as water; see [Water names](../getting-started/preparing-inputs.md#water-names) |

On the fast path, water pairs found by the hydrogen-bond analysis are labelled
`hbond` and other close water pairs `vdw`. The detailed path uses only the
hydrogen-bond detector for pairs with a water.

### Individual waters and water sites

With `water_mode="individual"`, each water keeps its residue number. A water
that diffuses away and is replaced by another gives two different contacts, so
individual-water occupancies are low on long trajectories. Use it for short
trajectories or when water identity matters.

With `water_mode="clustered"`, KINSHIP aligns the sampled frames on the
protein, builds a water-oxygen density grid, and turns density maxima into
sites. Each water on each frame is replaced by the site it sits in, so a site
that is occupied by different waters over time is one contact. Sites are
endpoints with name `WCL` and kind `water_site`, numbered above every residue
number. `result.metadata["water_sites"]` maps each site number to its center
(Å, in the coordinates of the aligned frames).

| Option | Default | Effect |
|---|---|---|
| `site_density_threshold` | 1.0 | Minimum density, relative to bulk water, for a density maximum to become a site |
| `site_grid_spacing` | 0.5 | Density grid spacing in Å |
| `site_cutoff` | 1.5 | Distance in Å within which a water is assigned to a site |
| `water_model` | `"TIP3P"` | Solvent model used to convert density to bulk units: `TIP3P`, `TIP4P`, `SPC`, or `water`. A warning is printed while it is left at the default |
| `site_output` | `"water_density"` | Stem of the files written to the working directory: `<stem>.dx` (density map, bulk units), `<stem>.pdb` (one atom per site), and `<stem>_aligned.pdb` (the first aligned frame, which the sites line up with). `None` writes no files |

```python
sites = analyzer.analyze(
    "protein.prmtop",
    "trajectory.dcd",
    stride=10,
    include_waters=True,
    water_mode="clustered",
    water_model="TIP3P",
    active_region="protein and resid 7-15",   # P-loop
    active_region_radius=8.0,
    water_contacts_only=True,
    verbose=False,
)
site_rows = sites.to_dataframe()
print(f"{len(sites.metadata['water_sites'])} sites, {sites.n_interactions} water contacts")
```

Load `water_density_aligned.pdb`, `water_density.dx`, and `water_density.pdb`
in PyMOL or VMD to see where the sites are.

### Active region

An active region limits the waters to the neighborhood of a selection, often a
ligand or a binding site. It limits waters only: contacts between protein,
nucleic acid, and ligands are still analyzed everywhere unless
`water_contacts_only=True`. It applies to trajectories with
`include_waters=True`, on both paths.

| Option | Default | Effect |
|---|---|---|
| `active_region` | `None` | MDAnalysis selection, for example `"resname ATP"` or `"protein and resid 7-15"`. A ligand used here must also be named in `ligands=` for its own contacts to be kept |
| `active_region_radius` | 8.0 | Sphere radius in Å. The sphere is centered on the selection's center of geometry |
| `active_region_com` | `False` | Center the sphere on the selection's center of mass on frame 0 instead, fixed for the run |
| `active_region_only` | `True` | Analyze only waters in the region. When `False`, the region is not used to limit waters and `water_shell_radius` applies |

### The water-count limit

To stop a run before it spends hours on a full solvent box, KINSHIP counts the
waters it would analyze on each frame and raises an error above
`MAX_WATER_MOLECULES` (8200, in `kinship/core/constants.py`):

```text
RuntimeError: Stopping: 11084 waters would be included in the contact calculation
(limit 8200). Pass active_region to restrict the waters, or raise
MAX_WATER_MOLECULES in kinship/core/constants.py.
```

An 8 Å shell around a 200-residue protein holds about 3000 waters; a full
solvent box holds tens of thousands. When you hit the limit:

1. Pass `active_region` to analyze only the waters near the site you care
   about. This is usually the right fix.
2. In individual mode, lower `water_shell_radius`.
3. Only if you need every water, raise `MAX_WATER_MOLECULES` in
   `kinship/core/constants.py`. Expect long runs and high memory use.

!!! note
    In clustered mode, the density grid is built from every water in the box
    unless `active_region` is set; `water_shell_radius` does not limit it. A
    solvated box above the limit therefore needs `active_region` in clustered
    mode even when an 8 Å shell would be small enough.

For water networks, conserved water sites, hydration statistics, and water
importance scores, use [WatCon](watcon.md), which runs this analysis for you
and adds those tools.

## Performance

- Keep `fast=True` for protein trajectories. Switch to `fast=False` only for
  the cases listed in [Fast and detailed analysis](#fast-and-detailed-analysis).
- Use `stride` so that analyzed frames are roughly independent. Hundreds to a
  few thousand frames are usually enough for occupancies and KIF statistics.
- Set `n_jobs=-1` for long trajectories. The topology and trajectory must be
  files on disk.
- With waters, set `active_region` and, when only hydration matters,
  `water_contacts_only=True`. Water contacts usually far outnumber protein
  contacts.
- Use `first_res`/`last_res` to limit the analysis to a domain.
- Run long analyses as batch jobs, save the result, and load it later; see
  [Saving and loading](saving-loading.md).

## Next steps

- [Key interactions (KIF)](kif.md): rank contacts by correlation with a
  collective variable or by how well they separate states
- [Water networks (WatCon)](watcon.md): water sites and hydration networks
- [Saving and loading](saving-loading.md): HPC workflows
- [Visualization](visualization.md): PyMOL scripts sized by occupancy
