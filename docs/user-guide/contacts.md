# Contact Analysis

`ContactAnalyzer` finds the non-covalent contacts in one structure: which
residues touch, how (salt bridge, hydrogen bond, metal coordination, halogen
bond, hydrophobic, π–π, cation–π, van der Waals, base pairing, base stacking),
and through which part of each
residue. Every other workflow in KINSHIP (KIN, KIF, WatCon, PPN)
starts from the `ContactResult` it returns. This page covers single
structures; [Trajectory analysis](trajectory.md) covers MD trajectories.

```python
from kinship import ContactAnalyzer, InteractionType

analyzer = ContactAnalyzer()
result = analyzer.analyze("complex.pdb", ligands=["ATP"])

print(f"{result.n_interactions} contacts")
df = result.to_dataframe()
print(df["interaction_type"].value_counts())

hbonds = result.filter_by_type([InteractionType.HBOND])
print(f"{hbonds.n_interactions} hydrogen bonds")
```

The structure must contain hydrogens. See
[Preparing your system](../getting-started/preparing-inputs.md) for hydrogens,
protonation, chain IDs, ligands, water names, and non-standard residues.

## What is detected

A single structure runs the detailed detectors on every candidate residue pair.
The detectors run in priority order (base pair, base stacking, salt bridge,
hydrogen bond, metal coordination, halogen bond, cation–π, π–π, hydrophobic).
Metal coordination and halogen bonds need a named ligand: the metal ion, or
the ligand carrying the Cl, Br, or I. Van der Waals is a fallback: a pair
gets a `vdw` contact only when no other detector found one. One residue pair
can have several contacts, for example a side chain–side chain hydrogen bond
and a main chain–side chain hydrogen bond.

Each contact records the part of each residue involved. A protein residue's
parts are `mc` (main chain) and `sc` (side chain). A nucleotide's are `bb`
(phosphate backbone: P, its oxygens, O5′, and O3′), `su` (sugar: C1′–C5′,
O4′, and O2′), and `bs` (base). A van der Waals contact that touches more than
one part of a residue records `wc` (whole residue), and a named ligand is
always `whole`. The fast trajectory path keeps one contact per residue pair,
so its parts are those that formed its labelled type on any frame, `wc` when
several did; see [Labels on the fast and detailed paths](../concepts/interaction-types.md#labels-on-the-fast-and-detailed-paths).

The distance and angle criteria for each type are listed in
[Interaction types](../concepts/interaction-types.md). How detection runs is
described in [Contacts module](../development/contacts-module.md).

## Which molecules are analyzed

Protein and nucleic acid are always analyzed. Ligands are analyzed only when
named with `ligands=`, and waters only with `include_waters=True`. Ions and
other residues are left out with a warning that lists them. See
[Which molecules are analyzed](../getting-started/preparing-inputs.md#which-molecules-are-analyzed).

## Residue range

`first_res` and `last_res` limit the protein and nucleic-acid residues that are
analyzed. Both ends are included. Named ligands and waters are analyzed
wherever they are numbered.

```python
# Contacts of the N-terminal half of chain A only
n_half = analyzer.analyze("complex.pdb", first_res=2, last_res=90)
```

Both residues of a protein or nucleic-acid contact must be in the range;
contacts with named ligands and waters are kept for residues in the range.

## Choosing interaction types

`interaction_types` builds only the listed detectors. A common choice is to
leave out van der Waals contacts, which are numerous and mostly record
packing:

```python
specific = [
    InteractionType.SALT_BRIDGE,
    InteractionType.HBOND,
    InteractionType.HYDROPHOBIC,
    InteractionType.PI_PI,
    InteractionType.CATION_PI,
]
analyzer_no_vdw = ContactAnalyzer(interaction_types=specific)
result_no_vdw = analyzer_no_vdw.analyze("complex.pdb", ligands=["ATP"])
```

Because van der Waals is a fallback, leaving it out does not change which
salt bridges, hydrogen bonds, or other specific contacts are found. The same
list can be built as `[t for t in InteractionType if t != InteractionType.VDW]`.

The other constructor arguments set which residue pairs are considered:

| Argument | Default | Effect |
|---|---|---|
| `scoring` | `"binary"` | `"binary"`, `"sigmoid"`, or a scorer object; see [Scoring](#scoring) |
| `interaction_types` | all types | Detectors to run |
| `min_sequence_separation` | 3 | Residues in the same chain must be at least this many apart. The default skips neighbors i±1 and i±2; pass 1 to include them |
| `max_ca_distance` | 20.0 | Residue pairs are skipped when their representative atoms (CA or backbone O for protein, C4′ or P for nucleic acid, any heavy atom for ligands and waters) are all farther apart than this, in Å |

Detector cutoffs are not constructor arguments.

Networks build their own analyzer. Pass the same arguments as
`contact_analyzer_config`, for example
`KINNetwork("no_vdw", contact_analyzer_config={"interaction_types": specific})`.

## Scoring

The scorer decides the per-frame score of each contact. It matters only for
trajectories:

| Analysis | Scores | Occupancy of each contact |
|---|---|---|
| Single structure | None (`result.scores` is `None`) | 1 |
| Trajectory, fast path (default) | Binary or sigmoid, per frame | Fraction of frames with a score above 0 |
| Trajectory, detailed path (`fast=False`) | Always binary; a sigmoid scorer is ignored with a warning | Fraction of frames the contact is detected |

For a single structure, `scoring="sigmoid"` only sets `result.scoring_type`.

**Binary** (`BinaryScorer`, KIN-style): 1 on a frame when the closest
heavy-atom distance is within `cutoff` (default 4.5 Å), else 0.

**Sigmoid** (`SigmoidScorer`, KIF-style): the sum, over atom pairs within
`cutoff`, of

$$
\text{score} = \sum \frac{1}{1 + e^{k(d - d_0)}}
$$

where $d$ is the atom-pair distance, $d_0$ the `midpoint` (default 4.0 Å),
and $k$ the `steepness` (default 5.0). `cutoff` defaults to 6.0 Å. The score is
continuous, so small distance changes around a cutoff do not flip a contact on
and off, and it grows with the number of atoms in contact. Use it when the
scores feed regression or classification (KIF).

Scorer arguments go straight to `ContactAnalyzer`:

```python
sigmoid_analyzer = ContactAnalyzer(scoring="sigmoid", midpoint=4.0, steepness=5.0, cutoff=6.0)
```

To see how a scorer behaves, score single distances:

```python
from kinship.contacts import BinaryScorer, SigmoidScorer

binary = BinaryScorer(cutoff=4.5)
sigmoid = SigmoidScorer(midpoint=4.0, steepness=5.0, cutoff=6.0)
strict = SigmoidScorer(midpoint=3.5, steepness=10.0, cutoff=5.0)

for d in [3.0, 3.5, 4.0, 4.5, 5.0, 6.0]:
    print(f"{d:.1f} Å  binary={binary.score(d):.0f}  "
          f"sigmoid={sigmoid.score(d):.3f}  strict={strict.score(d):.3f}")
```

A scorer object can be passed in place of the name:
`ContactAnalyzer(scoring=strict)`.

## Waters in a single structure

`include_waters=True` adds hydrogen bonds between waters and protein, nucleic
acid, or named ligands, and between waters. Only waters within
`water_shell_radius` (default 8 Å) of any protein, nucleic-acid, or
named-ligand atom are analyzed; pass `None` to analyze every water.
`water_contacts_only=True` skips contacts between non-water residues, which is
useful when only the hydration network is wanted.

```python
hydrated = analyzer.analyze(
    "protein.pdb",
    include_waters=True,
    water_shell_radius=5.0,   # first hydration shell
)
waters = hydrated.to_dataframe()
water_rows = waters[(waters["endpoint1_kind"] == "water") | (waters["endpoint2_kind"] == "water")]
print(f"{len(water_rows)} of {hydrated.n_interactions} contacts involve a water")
```

Water contacts are slow on a single structure (tens of seconds for a small
protein with an 8 Å shell), because each water is a residue. A smaller
`water_shell_radius` is the main way to speed this up. Water endpoints have
kind `water`. For water networks, conserved water sites, and hydration
statistics, use [WatCon](watcon.md).

## Working with a ContactResult

`analyze()` returns a `ContactResult`:

| Attribute | Contents |
|---|---|
| `interactions` | List of `Interaction` objects |
| `n_interactions` | Number of contacts |
| `scores` | Per-frame scores, frames × contacts (`None` for a single structure) |
| `n_frames` | Number of analyzed frames (1 for a single structure) |
| `scoring_type` | `"binary"` or `"sigmoid"` (`"continuous"` for loaded KIF files) |
| `source_file` | The topology or structure path |
| `metadata` | Analysis settings, for example `first_res`, `last_res`, `ligands`, and `prepped_pdb` when chain IDs were assigned |

Each `Interaction` has `endpoint1`, `endpoint2`, `interaction_type`, and
`distance` (Å, for the detected atom pair). Each endpoint has `name`,
`number`, `chain`, `part`, `kind` (`protein`, `nucleic_acid`, `ligand`,
`water`, or `water_site`), and `is_water`.

```python
for interaction in hbonds.interactions[:5]:
    a, b = interaction.endpoint1, interaction.endpoint2
    print(f"{a.name}{a.number}{a.chain} {a.part} -- {b.name}{b.number}{b.chain} {b.part}: "
          f"{interaction.interaction_type.to_string()} {interaction.distance:.2f} Å")
```

`interaction.to_string()` gives a short label such as `PRO2 GLN52 hbond mc-sc`.

### DataFrame

`to_dataframe()` gives one row per contact:

| Column | Contents |
|---|---|
| `contact_id` | Label such as `PRO2-GLN52_hbond` (not unique when a pair has several contacts of one type through different parts) |
| `interaction_key` | Unique identifier of the contact; matches the column names of `result.scores` |
| `endpoint1_kind`, `endpoint2_kind` | `protein`, `nucleic_acid`, `ligand`, `water`, or `water_site` |
| `res1_name`, `res1_num`, `res2_name`, `res2_num` | Residues |
| `interaction_type` | `saltbridge`, `hbond`, `metal`, `halogenbond`, `hydrophobic`, `pipi`, `cationpi`, `basepair`, `basestacking`, or `vdw` |
| `res1_part`, `res2_part` | `mc` or `sc` (protein), `bb`, `su`, or `bs` (nucleotide), `wc`, or `whole` (ligand) |
| `distance` | Distance in Å |
| `occupancy` | 1 for a single structure; fraction of frames for a trajectory |

Chains are not columns. Use the `Interaction` objects when you need them.

```python
df = result.to_dataframe()
df.to_csv("contacts.csv", index=False)
print(df.groupby("interaction_type").size())
```

### Filtering methods

Each returns a new `ContactResult`, with its score columns kept in step:

| Method | Keeps |
|---|---|
| `filter_by_type([InteractionType.HBOND, ...])` | Contacts of the listed types |
| `filter_by_occupancy(min_occupancy=0.5)` | Contacts present in at least this fraction of frames (every contact of a single structure passes) |
| `without_ligands()` | Contacts that do not involve a named ligand |

```python
polar = result.filter_by_type([InteractionType.HBOND, InteractionType.SALT_BRIDGE])
apo_like = result.without_ligands()
print(f"{result.n_interactions - apo_like.n_interactions} contacts involve the ligand")
```

`without_ligands()` lets one analysis with ligands be compared with itself
without them; see [Ligands](ligands.md#with-and-without-ligands).

### Merging results

`merge()` combines two results into a new one:

```python
hbond_part = result.filter_by_type([InteractionType.HBOND])
salt_part = result.filter_by_type([InteractionType.SALT_BRIDGE])
combined = hbond_part.merge(salt_part, name="polar")
print(combined.n_interactions)
```

Each contact may appear only once in a result, so the two inputs must not share
contacts. When one input is a trajectory and the other a single structure, the
single-structure contacts are scored as present on every frame. Merging
geometric contacts with AP-Net ligand energies is described in
[Ligands](ligands.md#merging-geometric-and-ap-net-contacts).

### Occupancies and per-frame scores

`get_occupancies()` returns a dictionary of occupancies keyed by interaction
key token; on a single structure every value is 1.0.
`get_scores_for_contact()` returns the per-frame scores of one contact, for
trajectories; see
[Trajectory analysis](trajectory.md#occupancy-and-per-frame-scores).

## Filtering after detection

For selections the methods above do not cover, filter the interaction list or
the DataFrame.

```python
# Contacts that touch residues 50-100
region = [
    i for i in result.interactions
    if any(isinstance(e.number, int) and 50 <= e.number <= 100
           for e in (i.endpoint1, i.endpoint2))
]

# Contacts of one residue
res_60 = [i for i in result.interactions if 60 in (i.endpoint1.number, i.endpoint2.number)]

# Side chain-side chain contacts only
side_chain = [i for i in result.interactions if i.endpoint1.part == "sc" and i.endpoint2.part == "sc"]

# Contacts without waters (for a result with include_waters=True)
no_water = [i for i in hydrated.interactions if not i.endpoint1.is_water and not i.endpoint2.is_water]

# The same in pandas
df = result.to_dataframe()
close_hbonds = df[(df["interaction_type"] == "hbond") & (df["distance"] < 3.0)]
print(len(region), len(res_60), len(side_chain), len(no_water), len(close_hbonds))
```

A network holds the same contacts and adds its own filters, for example
`kin.get_interactions(interaction_type=InteractionType.HBOND, min_frequency=0.7)`;
see [Network operations](network-operations.md).

## Next steps

- [Trajectory analysis](trajectory.md): contacts over an MD trajectory
- [Saving and loading](saving-loading.md): keep results for later
- [Shared networks (KIN)](kin.md): compare contacts across homologs
- [Visualization](visualization.md): PyMOL scripts
