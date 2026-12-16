# Key Interactions (KIF)

KIF ranks the contacts in an MD trajectory by how closely they follow a conformational change.
Give it a target for every analyzed frame. A continuous target (an RMSD, a distance, a dihedral)
is scored by Pearson correlation and mutual information. Two conformational states are scored by
Jensen-Shannon distance and mutual information. The top-ranked contacts and residues are the
candidates for regulating the change.

The workflow follows the Key Interactions Finder (KIF) method. Water-site importance scored
against a collective variable is part of the [WatCon workflow](watcon.md).

## Minimal example

```python
import MDAnalysis as mda
from kinship.kif import KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe, selection="protein and name CA")

kif = KIFNetwork("adk_rmsd")
kif.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    target_type="continuous",
)

importance = kif.calculate_importance_scores(method="correlation")
for name, score in kif.get_top_interactions(n=10):
    print(f"{name}: {score:.3f}")
```

`KIFNetwork` scores protein contacts frame by frame with sigmoid scoring, then ranks every contact
against the target. Prepare the topology and trajectory as described in
[Preparing inputs](../getting-started/preparing-inputs.md).

## Choosing a target

### Collective variables

The functions in `kinship.analysis.collective_variables` read a collective variable (CV) from an
MDAnalysis `Universe`, one value per trajectory frame.

| Function | Returns | Main arguments |
|---|---|---|
| `extract_rmsd` | RMSD in Å | `selection` (default `"protein and name CA"`), `reference` (Universe or AtomGroup; default first frame), `superposition` (default True) |
| `extract_distance` | Distance in Å | `selection1`, `selection2`, `use_center_of_mass` (default True; False uses the first atom of each selection) |
| `extract_angle` | Angle in degrees, at `selection2` | `selection1`, `selection2`, `selection3`, `use_center_of_mass` (default True) |
| `extract_dihedral` | Dihedral in degrees, -180 to 180 | `selection1` to `selection4`, `use_center_of_mass` (default False) |
| `extract_radius_of_gyration` | Radius of gyration in Å | `selection` (default `"protein"`) |
| `extract_custom` | Whatever your function returns | `extractor_func`, called once per frame with the Universe |
| `normalize_cv` | Rescaled array | `method="minmax"` (0 to 1) or `"zscore"` (mean 0, standard deviation 1) |

```python
from kinship.analysis.collective_variables import (
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
    normalize_cv,
)

# Distance between the centers of mass of two domains
domain_distance = extract_distance(
    universe,
    selection1="resid 1-50 and name CA",
    selection2="resid 100-150 and name CA",
)

# Distance between two specific atoms
ca_distance = extract_distance(
    universe,
    selection1="resid 50 and name CA",
    selection2="resid 150 and name CA",
    use_center_of_mass=False,
)

# Angle with its vertex at residue 50
hinge_angle = extract_angle(
    universe,
    selection1="resid 10 and name CA",
    selection2="resid 50 and name CA",
    selection3="resid 90 and name CA",
)

# Backbone phi of residue 50
phi = extract_dihedral(
    universe,
    selection1="resid 49 and name C",
    selection2="resid 50 and name N",
    selection3="resid 50 and name CA",
    selection4="resid 50 and name C",
)

# Compactness
rog = extract_radius_of_gyration(universe, selection="protein")

# Any per-frame quantity: here the z coordinate of the protein center of mass
def z_position(u):
    return u.select_atoms("protein").center_of_mass()[2]

z_com = extract_custom(universe, z_position)

scaled = normalize_cv(domain_distance, method="minmax")
standardized = normalize_cv(domain_distance, method="zscore")
```

To measure RMSD against a separate reference structure, pass it as `reference`. The `selection`
is applied to both and must pick the same atoms in the same order.

```python
reference = mda.Universe("reference.pdb")
rmsd_to_reference = extract_rmsd(universe, reference=reference, selection="protein and name CA")
```

Correlation and mutual information do not depend on the scale of the target, so `normalize_cv` is
only needed when you want comparable numbers across CVs (for example, to plot them together).

### One target value per analyzed frame

`target_values` must have one value for each frame that was analyzed. The CV functions always read
every frame, so when you analyze with `stride`, slice the CV with the same stride:

```python
rmsd_strided = extract_rmsd(universe)[::10]

kif_strided = KIFNetwork("adk_rmsd_strided")
kif_strided.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd_strided,
    stride=10,
)
```

A length mismatch raises a `ValueError` when scores are calculated. A target computed from a
different trajectory that happens to have the same number of frames is not detected, so compute the
CV from the same trajectory file you analyze.

### Two states

For two states in one trajectory, pass one label per analyzed frame and `target_type="categorical"`.
The labels can be numbers or strings, and there must be exactly two distinct values.

```python
import numpy as np

# For example, 0 = closed and 1 = open, assigned from a CV threshold
state_labels = (domain_distance > np.median(domain_distance)).astype(int)

kif_states = KIFNetwork("adk_states")
kif_states.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=state_labels,
    target_type="categorical",
)

js = kif_states.calculate_importance_scores(method="js_distance")
for name, score in kif_states.get_top_interactions(n=15):
    print(f"{name}: JS = {score:.3f}")
```

When the two states come from separate trajectories, use
[`ClassificationAnalyzer`](#two-states-classificationanalyzer).

## KIFNetwork

### Adding a trajectory

`add_trajectory(topology, trajectory, target_values, target_type="continuous", **analyze_kwargs)`
analyzes the trajectory with a `ContactAnalyzer` and stores the result and the target.

| Argument | Meaning |
|---|---|
| `topology`, `trajectory` | Files read by MDAnalysis |
| `target_values` | One value per analyzed frame: CV values, or two state labels |
| `target_type` | `"continuous"` (regression) or `"categorical"` (two states) |
| `**analyze_kwargs` | Passed to `ContactAnalyzer.analyze`, for example `stride`, `first_res`, `last_res`, `ligands`, `fast`, `n_jobs`. `include_waters` defaults to False here |

A `KIFNetwork` holds one trajectory. A second `add_trajectory` call replaces the first. To compare
trajectories, use one `KIFNetwork` per trajectory (see
[Comparing two trajectories](#comparing-two-trajectories)).

The contact analyzer uses sigmoid scoring. Pass other `ContactAnalyzer` settings through
`contact_analyzer_config`. The fast trajectory path (`fast=True`, the default) does not apply an
`interaction_types` filter (it still reports van der Waals contacts, for example), so use
`fast=False` together with `interaction_types` when you want to exclude types:

```python
from kinship import InteractionType

kif_no_vdw = KIFNetwork(
    "adk_no_vdw",
    contact_analyzer_config={
        "interaction_types": [t for t in InteractionType if t != InteractionType.VDW],
    },
)
kif_no_vdw.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    fast=False,
)
```

### Scoring methods

`calculate_importance_scores(method="auto")` scores every contact and returns a dictionary from
contact name to score. The available methods depend on `target_type`:

| `target_type` | `method` | Score |
|---|---|---|
| `"continuous"` | `"auto"`, `"correlation"` | Absolute Pearson correlation, \|r\| |
| `"continuous"` | `"mutual_info"`, `"mi"` | Mutual information |
| `"categorical"` | `"auto"`, `"js_distance"`, `"js"`, `"chisquare"` | Jensen-Shannon distance |
| `"categorical"` | `"mutual_info"`, `"mi"` | Mutual information |

`"chisquare"` is kept as a name for the categorical default; it computes the Jensen-Shannon
distance, not a chi-square test. `KIFNetwork` reports |r| so that contacts that break and contacts
that form during the change rank together; the [importance table](#importance-table) has the sign
in its `correlation` column.

The calculation is done by a `RegressionAnalyzer` or `ClassificationAnalyzer`, which stays on the
network as `kif.regression_analyzer` or `kif.classification_analyzer` for the export and statistics
methods described below.

```python
mi = kif.calculate_importance_scores(method="mutual_info")
```

### Top contacts and residues

`get_top_interactions(n=10)` returns the `n` highest `(name, score)` pairs from the most recent
`calculate_importance_scores` call, and calculates scores with `method="auto"` if none exist yet.

`calculate_residue_importance()` sums the scores of every contact a residue takes part in. Keys
are `NAME-NUMBER-CHAIN` residue labels.

```python
kif.calculate_importance_scores(method="correlation")

residues = kif.calculate_residue_importance()
for residue, score in sorted(residues.items(), key=lambda item: item[1], reverse=True)[:5]:
    print(f"{residue}: {score:.3f}")
```

Contact names are interaction tokens such as
`protein|ARG|167|AKeco|None::protein|THR|163|AKeco|None::vdw::sc-sc` (molecule kind, residue name,
number, and chain of each endpoint, then the interaction type and the main-chain/side-chain parts).
To print a shorter label, look the token up in the result:

```python
interactions = kif.contact_result.interaction_index
for name, score in kif.get_top_interactions(n=5):
    print(f"{interactions[name].to_string()}: {score:.3f}")
```

`analyze()` returns the network summary together with `interaction_importance`,
`residue_importance`, `top_interactions` (top 20), `interaction_frequencies`, `num_frames`, and
`target_type`.

```python
summary = kif.analyze()
print(summary["num_frames"], summary["target_type"])
```

### Importance table

`importance_table(n=None, merge_overlapping=True)` returns the `n` most important contacts (all of
them with `None`) as a DataFrame, one row per contact, highest score first.
`importance_to_csv(path, n=None, merge_overlapping=True)` writes the same table to four decimal
places. Scores are calculated with `method="auto"` if none exist yet.

```python
kif.calculate_importance_scores(method="correlation")
kif.importance_to_csv("kif_top50.csv", n=50)

table = kif.importance_table(n=20)
print(table[["rank", "res1_name", "res1_num", "res2_name", "res2_num",
             "interaction_type", "score", "correlation"]])
```

| Column | Meaning |
|---|---|
| `rank` | 1 for the highest score |
| `res1_name`, `res1_num`, `res1_chain`, `res1_part` | First residue and the part of it in the contact (`mc`, `sc`, `bb`, `su`, `bs`, `wc`, `whole`; see [Residue parts](../concepts/interaction-types.md#residue-parts)) |
| `res2_name`, `res2_num`, `res2_chain`, `res2_part` | Second residue |
| `interaction_type` | Type of the contact, or of every merged contact joined by `+` in score order, for example `saltbridge+hbond` |
| `score` | Importance score (absolute value; the best member's for a merged row) |
| `member_scores` | The score of every contact in the row, in the order of `interaction_type`, for example `0.7981+0.7466` |
| `correlation` | Continuous targets: signed Pearson r between the contact's per-frame score and the target. Positive means the contact forms more as the target grows. With `method="correlation"`, `score` is its absolute value |
| `occupancy_<state>` | Categorical targets, one column per state, named after the state labels (for example `occupancy_open` and `occupancy_closed`): the contact's occupancy in that state's frames. Replaces `correlation` |
| `occupancy` | Fraction of all frames with the contact (the mean score for continuous scoring) |
| `interaction` | Contact key, or the keys of every merged contact joined by `;` |

The direction (`correlation` or `occupancy_<state>`) and `occupancy` columns describe a merged
row's best-scoring contact.

#### Merged rows

The detectors run independently (see
[Overlapping contacts](../concepts/interaction-types.md#overlapping-contacts)), so one physical
contact can be found as two types. An Arg side chain hydrogen-bonded to a DNA phosphate is a
charge-assisted hydrogen bond: in most frames it passes both the salt-bridge test and the
hydrogen-bond test, and KIF scores two contacts with nearly the same per-frame values. In one
Rob–DNA trajectory, Arg90–DT305 had the salt bridge in 43% of frames and the hydrogen bond in
40%, both together in 40%, and the two contacts correlated with each other at r = 0.94. Ranked
separately, they would take two places in the table for one interaction.

With `merge_overlapping=True`, contacts that join the **same two residues through the same parts**
and are **not van der Waals** become one row:

```text
rank  res1    part  res2    part  interaction_type   score   member_scores   correlation
1     ARG90   sc    DT305   bb    saltbridge+hbond   0.7981  0.7981+0.7466   0.7981
2     ARG90   sc    DC307   bs    vdw                0.7112  0.7112         -0.7112
```

Rows are ranked by their best contact, and `n` counts rows, so `n=50` can hold more than 50
contacts. Two kinds of contact are never merged:

- **Van der Waals contacts.** A `vdw` contact is recorded for a residue pair only in frames where
  no other type was found for it, so it never overlaps a specific contact of the same pair. It
  is a different state, "touching but without a specific contact", and often moves the other
  way. Arg90 against DG306, for instance, made a vdW contact with the base when the helix was
  close (r = −0.62) and a salt bridge with the phosphate when it moved away (r = +0.50). Merging
  would hide that switch.
- **Contacts through different parts.** `sc-bb` and `sc-bs` between the same two residues are
  different contacts and stay separate rows.

Contacts on the fast trajectory path have one type per residue pair, so merging changes nothing
there. Merging only affects the table and `visualize()`. Importance scores,
`get_top_interactions()`, and residue importance stay per contact. Pass
`merge_overlapping=False` for one row per contact.

### Visualization

`visualize(output_path, top_n=20, merge_overlapping=True)` writes PyMOL scripts that draw the
contacts of the first `top_n` rows of the [importance table](#importance-table) as dashes and
their residues as spheres sized by residue importance. Each contact of a merged row is drawn as its
own dash, so `top_n=20` can draw more than 20 dashes, and the script shows the same contacts as
`importance_table(n=20)`. Dashes join the residues' CA atoms (or a nucleotide's C4′), so the
contacts of a merged row sit on top of each other. They are separate objects, colored by type,
that can be shown and hidden one at a time. `"kif_importance.pml"` writes
`visualization/kif_importance_kif_importance_interactions.pml` and
`visualization/kif_importance_kif_importance_residues.pml`. Dashes are colored by interaction type
unless `color_by_type=False`. See [Visualization](visualization.md) for loading the scripts.

```python
paths = kif.visualize("kif_importance.pml", top_n=20)
print(paths)
```

### From an existing contact result

`KIFNetwork.from_result(result, target_values=None, name=None)` builds a network on a
`ContactResult` you already have, with a continuous target. Use it to avoid analyzing a trajectory
twice, for example when the same contacts are scored against several CVs.

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("protein.prmtop", "trajectory.dcd")

kif_rmsd = KIFNetwork.from_result(result, target_values=rmsd, name="vs_rmsd")
kif_rog = KIFNetwork.from_result(result, target_values=rog, name="vs_rog")

print(kif_rmsd.get_top_interactions(n=5))
print(kif_rog.get_top_interactions(n=5))
```

### Contacts from another source

`add_frame_interactions(frame_interactions, target_value)` appends one frame: a list of
`Interaction` objects present in that frame and the target for it. Contacts are scored 1 when
present and 0 when absent. Set the target type with `set_target_type`. This is useful for contacts
read from another program or for testing.

```python
from kinship import Endpoint, Interaction

def contact(name1, num1, name2, num2, kind):
    return Interaction(
        Endpoint.from_residue(name1, num1, chain="A"),
        Endpoint.from_residue(name2, num2, chain="A"),
        kind,
    )

rng = np.random.default_rng(42)
manual = KIFNetwork("manual_states")
manual.set_target_type("categorical")
for frame in range(100):
    state = "closed" if frame < 40 else "open"
    present = [contact("ALA", 10, "GLY", 15, InteractionType.HBOND)]
    if state == "closed" and rng.random() > 0.2:
        present.append(contact("SER", 20, "ASP", 25, InteractionType.HBOND))
    if state == "open" and rng.random() > 0.2:
        present.append(contact("PHE", 30, "TRP", 35, InteractionType.HYDROPHOBIC))
    manual.add_frame_interactions(present, state)

manual.calculate_importance_scores(method="js_distance")
print(manual.get_top_interactions(n=3))
```

## Continuous targets: RegressionAnalyzer

`RegressionAnalyzer` scores the contacts of one trajectory result against a continuous target and
keeps the sign of the correlation. Use it directly when you want signed correlations, the bottom of
the ranking, or a table of all scores.

```python
from kinship.analysis import RegressionAnalyzer

reg = RegressionAnalyzer(contact_result=result, target_values=rmsd)
correlations = reg.calc_linear_correlation()
mutual_info = reg.calc_mutual_information()

for name, r in reg.get_top_interactions(n=10, method="correlation"):
    print(f"{name}: r = {r:+.3f}")
```

| Argument | Default | Meaning |
|---|---|---|
| `contact_result` | required | Trajectory `ContactResult` with per-frame scores |
| `target_values` | required | 1D array, one value per frame of the result |
| `out_dir` | `""` | Directory for `save_result=True` files |
| `scale_features` | True | Min-max scale each contact's scores to 0-1 before mutual information |
| `score_channel` | None | Score a named channel (for example `"sapt_energy"`) instead of the contact scores |

### Pearson correlation

`calc_linear_correlation()` returns the signed Pearson r of each contact's per-frame score against
the target, ordered by |r|. A contact whose score never changes gets r = 0.

- r > 0: the contact strengthens (or forms more often) as the target increases.
- r < 0: the contact weakens (or breaks) as the target increases.

### Mutual information

`calc_mutual_information()` estimates the mutual information between each contact's scaled score
and the target with scikit-learn's `mutual_info_regression`. It also detects non-linear
relationships, such as a contact present only at intermediate values of the target. As in KIF, the
reported value is exp(MI) - 1; it is 0 for no dependence and has no fixed upper bound.

### Ranking and export

`get_top_interactions(n, method)` and `get_bottom_interactions(n, method)` take `method="correlation"`
(the default) or `"mutual_info"` (`"mi"`), and calculate the scores if needed. For correlation the
ranking is by |r| and the signed r is returned. The bottom of the ranking lists contacts that do not
follow the target, which are useful as controls.

```python
for name, r in reg.get_bottom_interactions(n=5, method="correlation"):
    print(f"{name}: r = {r:+.3f}")

df = reg.to_dataframe()
reg.to_csv("regression_results.csv")
reg.summarize()
```

`to_dataframe()` columns (sorted by |r| when correlations exist, otherwise by mutual information):

| Column | Meaning |
|---|---|
| `feature` | Contact name (interaction token) |
| `mutual_information` | Present after `calc_mutual_information` |
| `linear_correlation` | Signed Pearson r, after `calc_linear_correlation` |
| `abs_correlation` | \|r\| |
| `occupancy` | Fraction of frames with a score above 0 |

`to_csv` writes the same table with two decimal places. With `out_dir` set, `save_result=True` on
`calc_linear_correlation` or `calc_mutual_information` writes
`Linear_Correlations_Per_Feature_Scores.csv` or `Mutual_Information_Per_Feature_Scores.csv`.

`analyze_regression(contact_result, target_values, methods=None, out_dir="")` builds the analyzer
and runs both methods (or those listed in `methods`) in one call, saving files when `out_dir` is
given:

```python
from kinship.analysis import analyze_regression

reg = analyze_regression(result, rmsd, out_dir="regression_output")
print(reg.get_top_interactions(n=5))
```

## Two states: ClassificationAnalyzer

`ClassificationAnalyzer` compares the contacts of two states, each given as its own trajectory
result, and ranks contacts by how well they tell the states apart. Use it for open versus closed
trajectories, apo versus bound, wild type versus mutant, or two protonation states.

```python
from kinship.analysis import ClassificationAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
state_a = analyzer.analyze("stateA.prmtop", "stateA.dcd")
state_b = analyzer.analyze("stateB.prmtop", "stateB.dcd")

classifier = ClassificationAnalyzer(
    results={"StateA": state_a, "StateB": state_b},
    class_names=["StateA", "StateB"],
)
js = classifier.calc_js_distances()
mi = classifier.calc_mutual_information()

for name, score in classifier.get_top_interactions(n=10, method="js_distance"):
    print(f"{name}: JS = {score:.3f}")
```

`class_names` must contain exactly two names, each a key of `results`. For more than two states,
compare them in pairs. The analysis uses the union of the contacts in both results; a contact
missing from one state's result is scored 0 in every frame of that state. A contact is matched between
states by its residue names, numbers, and chains, its interaction type, and the main-chain or
side-chain parts involved, so both states must use the same numbering. The analyzer also
accepts `out_dir`, `scale_features`, and `score_channel`, as `RegressionAnalyzer` does.

### Jensen-Shannon distance

`calc_js_distances(kde_bandwidth=0.02)` measures how different the distribution of a contact's
score is between the two states:

1. Each contact's scores are min-max scaled to 0-1 across the frames of both states together.
2. For each state, a Gaussian kernel density estimate (bandwidth 0.02) gives the distribution of the
   scaled score on a grid from 0 to 1.
3. The Jensen-Shannon distance (base 2) between the two distributions is the score: 0 for identical
   distributions, 1 for distributions that do not overlap.

### Contacts that never change within a state

A contact whose score is the same in every frame of one state, most often a contact that never
forms in that state, still gets a density estimate: a narrow peak at that value. This is how the
original KIF treats it. As a result:

- A contact that never forms in one state and is present in most frames of the other scores close
  to 1.
- A contact that never forms in one state and forms only in a small fraction of the other state's
  frames scores lower, because most of the other state's distribution also sits at 0.
- A contact with the same constant value in both states scores 0.

Earlier KINSHIP versions (before November 2026) gave such contacts a flat distribution instead, which
under-ranked contacts that are absent in one state. Rankings from those versions can differ.

### Mutual information

`calc_mutual_information()` estimates how much a contact's scaled score tells you about which state
a frame belongs to, using scikit-learn's `mutual_info_classif`. The value is reported as
exp(MI) - 1, as in KIF.

### Class statistics and export

`get_top_interactions` and `get_bottom_interactions` take `method="js_distance"` (`"js"`, the
default) or `"mutual_info"` (`"mi"`). The bottom of the ranking lists contacts that behave the same
in both states.

`get_class_statistics(name)` returns, for each state, the mean, standard deviation, minimum, and
maximum of the unscaled score, and the occupancy (fraction of frames with a score above 0).

```python
for name, score in classifier.get_top_interactions(n=5, method="js"):
    stats = classifier.get_class_statistics(name)
    print(f"{name}: JS = {score:.3f}")
    for state in classifier.class_names:
        print(f"  {state}: mean = {stats[state]['mean']:.3f}, occupancy = {stats[state]['occupancy']:.0%}")

for name, score in classifier.get_bottom_interactions(n=5, method="js"):
    print(f"{name}: JS = {score:.3f}")

df = classifier.to_dataframe()
classifier.to_csv("classification_results.csv")
classifier.summarize()
```

`to_dataframe()` columns (sorted by JS distance when calculated, otherwise by mutual information):

| Column | Meaning |
|---|---|
| `feature` | Contact name (interaction token) |
| `mutual_information` | Present after `calc_mutual_information` |
| `js_distance` | Present after `calc_js_distances` |
| `occupancy_<state>` | Fraction of that state's frames with a score above 0, one column per state |

With `out_dir` set, `save_result=True` writes `Jensen_Shannon_Per_Feature_Scores.csv` or
`Mutual_Information_Per_Feature_Scores.csv`. `analyze_classification` runs both methods in one
call:

```python
from kinship.analysis import analyze_classification

classifier = analyze_classification(
    results={"StateA": state_a, "StateB": state_b},
    class_names=["StateA", "StateB"],
    methods=["js_distance", "mutual_info"],
    out_dir="classification_output",
)
print(classifier.js_distances)
```

Use trajectories with similar sampling for the two states (comparable length and equilibration).
A much shorter trajectory gives a noisier distribution and can inflate JS distances.

## Comparing two trajectories

There are two questions you can ask of two trajectories:

- **Which contacts differ between them?** Treat each trajectory as a state and use
  [`ClassificationAnalyzer`](#two-states-classificationanalyzer).
- **Does the same conformational change depend on different contacts?** Score each trajectory
  against its own CV with its own `KIFNetwork`, then compare the rankings:

```python
import pandas as pd

rmsd_wt = extract_rmsd(mda.Universe("wt.prmtop", "wt.dcd"))
rmsd_mut = extract_rmsd(mda.Universe("mut.prmtop", "mut.dcd"))

kif_wt = KIFNetwork("WT")
kif_wt.add_trajectory("wt.prmtop", "wt.dcd", target_values=rmsd_wt)

kif_mut = KIFNetwork("MUT")
kif_mut.add_trajectory("mut.prmtop", "mut.dcd", target_values=rmsd_mut)

comparison = pd.DataFrame({
    "WT": kif_wt.calculate_importance_scores(method="correlation"),
    "MUT": kif_mut.calculate_importance_scores(method="correlation"),
}).fillna(0.0)
comparison["difference"] = (comparison["WT"] - comparison["MUT"]).abs()
print(comparison.sort_values("difference", ascending=False).head(10))
```

A contact found in only one trajectory is missing from the other's scores and is filled with 0.

## Interpreting scores

- **Correlation.** |r| close to 1 means the contact score rises or falls in step with the target.
  As a rough guide, |r| above 0.7 is strong and above 0.4 moderate, but with few frames, or with
  consecutive frames that are not independent, large |r| values occur by chance. Analyze enough
  frames to cover the change several times if you can.
- **Mutual information.** Higher is more informative. Values have no fixed upper bound and depend
  on the number of frames, so compare them within one analysis, not across analyses. The estimate
  is noisy for short trajectories.
- **Jensen-Shannon distance.** 0 means the contact behaves the same in both states, 1 means its
  score distributions do not overlap.
- **Correlation versus mutual information.** A contact high on mutual information and low on
  correlation follows the target non-linearly. JS distance and mutual information can also rank
  contacts differently; a contact with a high JS distance and low mutual information often reflects
  a difference in a few frames rather than a consistent one.
- **Residue importance.** Because it is a sum over contacts, residues with many contacts (large
  side chains, buried residues) score higher. Check which contacts contribute before drawing
  conclusions about a residue.
- **Correlation is not cause.** A high-ranked contact changes with the target; whether it drives
  the change needs other evidence, such as a mutation or a biased simulation.

## See also

- [Trajectory analysis](trajectory.md) for contact scoring along a trajectory
- [WatCon](watcon.md) for water-site importance against a collective variable
- [Visualization](visualization.md) for the PyMOL scripts
- API reference: [KIF](../api/kif.md) and [Analysis](../api/analysis.md)
