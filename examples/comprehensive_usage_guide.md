# KINSHIP Comprehensive Usage Guide

This guide matches the current KINSHIP API. Contact detection produces a `ContactResult`. The network classes are built on that result:

| Class | Default contacts | Purpose |
|-------|------------------|------------------|
| `ContactAnalyzer` | Configurable (binary by default) | Basic interaction analysis, no added frills |
| `KINNetwork` | Binary, no waters | Determine conserved interactions across structures |
| `KIFNetwork` | Sigmoid, no waters | Determine interactions important to a particular structural change |
| `WatConNetwork` | Binary, waters included | Describe water networks, with KIN- and KIF-style scoring |
| `ProteinPathNetwork` | Binary, no waters, plus peptide bonds | Find residues that relay communication from distal sites to a functional site (PPN) |

Every class analyzes protein and nucleic acid (DNA/RNA). A ligand is included only when it is named with `ligands=` (see [Ligands](#ligands)).

Water analysis belongs on `WatConNetwork`. `KINNetwork` and `KIFNetwork` default to `include_waters=False`. Passing `include_waters=True` to `add_structure` or `add_trajectory` overrides that, but their conservation and importance methods are built for macromolecule contacts.

## Table of Contents

1. [Setup](#setup)
2. [Before You Run](#before-you-run)
3. [ContactAnalyzer](#contactanalyzer)
4. [Interaction Types and Residue Parts](#interaction-types-and-residue-parts)
5. [KIN Network: Structure Comparison](#kin-network-structure-comparison)
6. [KIF Network: Trajectory Analysis](#kif-network-trajectory-analysis)
7. [WatCon Network: Water-Mediated Interactions](#watcon-network-water-mediated-interactions)
8. [Protein Path Network (PPN): Communication to a Site](#protein-path-network-ppn-communication-to-a-site)
9. [Combined Analyses](#combined-analyses)
10. [PyMOL Visualization](#pymol-visualization)
11. [Saving and Loading](#saving-and-loading)
12. [Advanced Features](#advanced-features)
13. [Tips and Best Practices](#tips-and-best-practices)
14. [Complete Workflow](#example-complete-workflow)
15. [Troubleshooting](#troubleshooting)

---

## Setup

```python
from kinship import (
    ContactAnalyzer,
    ContactResult,
    InteractionType,
    KINNetwork,
    KIFNetwork,
    WatConNetwork,
    ProteinPathNetwork,
)
from kinship.analysis.collective_variables import extract_rmsd, extract_distance
import numpy as np
import pandas as pd


def residue_id(interaction, first=True):
    """NAME-NUM-CHAIN token from an Interaction endpoint."""
    endpoint = interaction.endpoint1 if first else interaction.endpoint2
    return endpoint.node_id()
```

`Interaction` objects use `endpoint1` / `endpoint2`, not `res1_name` fields. Use `endpoint.node_id()`, `endpoint.is_water`, `endpoint.part`, and `interaction.interaction_type`. `interaction.to_string()` gives a short readable label.

---

## Before You Run

- **Add hydrogens.** Hydrogen bonds are detected from the donor–hydrogen–acceptor angle, so a structure without hydrogens raises a `ValueError`. Protonate every structure you compare with the same tool (see [Network differences](#network-differences)).
- **Make molecules whole.** Every molecule must be whole on every analyzed frame (`gmx trjconv -pbc mol -center`, cpptraj `autoimage`, or MDAnalysis `transformations.unwrap`). Distances ignore periodic images and split molecules are not detected, so a broken trajectory gives wrong or missing contacts **without an error**.
- **Name ligands.** Only ligands passed with `ligands=` are analyzed.
- **Use a topology with charges for fast trajectories** (prmtop, tpr, psf, pqr, mol2), or pass `fast=False`.
- **Slice collective variables to match `stride`.** The `extract_*` functions return one value per trajectory frame. With `stride=10`, pass `extract_rmsd(universe)[::10]`.
- **Chain IDs.** Missing chain IDs are assigned, and the labelled structure is written next to the input as `_prepped.pdb` / `_prepped.pqr`; its path is in `result.metadata["prepped_pdb"]`. Load that file in PyMOL. `kinship.preparation.prep_topology.labelled_universe(topology, trajectory)` returns a Universe labelled the same way.

Details: `docs/getting-started/preparing-inputs.md`.

---

## ContactAnalyzer

`ContactAnalyzer` is the detection engine. Networks wrap it; you can also use it alone and convert the result.

Constructor arguments are `scoring` (`"binary"`, `"sigmoid"`, or a scorer object), `interaction_types`, `min_sequence_separation` (3), and `max_ca_distance` (20 Å). Any other keyword goes to the scorer: binary takes `cutoff=4.5`; sigmoid takes `midpoint=4.0`, `steepness=5.0`, `cutoff=6.0`. Detector cutoffs are not constructor arguments, so `distance_cutoff` or `hbond_angle_cutoff` raise a `TypeError`.

```python
from kinship import ContactAnalyzer, InteractionType

# Binary occupancy (KIN-style) or sigmoid scores (KIF-style)
analyzer = ContactAnalyzer(scoring="binary")

result = analyzer.analyze("protein.pdb")
print(result.n_interactions)
print(result.to_dataframe().head())

hbonds = result.filter_by_type([InteractionType.HBOND])

# Trajectory: fast vectorized path by default
traj = ContactAnalyzer(scoring="sigmoid", midpoint=4.0).analyze(
    "top.prmtop", "traj.xtc", stride=10, fast=True, n_jobs=4
)
stable = traj.filter_by_occupancy(min_occupancy=0.5)
```

`analyze()` also takes `first_res` / `last_res` (they limit protein and nucleic-acid residues; ligands and waters are kept wherever they are numbered), `include_waters`, `water_shell_radius` (8.0 Å, `None` for every water), `water_names` (add names such as `"T3P"` to the defaults), and `water_contacts_only`.

`n_jobs` splits a trajectory across processes and needs the topology and trajectory as files on disk. Nucleic-acid trajectories always use the detailed path.

Exclude van der Waals (noisy; often a fallback for leftover close pairs):

```python
no_vdw = [t for t in InteractionType if t != InteractionType.VDW]
analyzer = ContactAnalyzer(scoring="binary", interaction_types=no_vdw)

# interaction_types is honored fully by the detailed detectors.
result = analyzer.analyze("top.prmtop", "traj.xtc", fast=False)
```

Three differences between the fast and detailed trajectory paths:

- On the fast path, `interaction_types` only switches off π–π, cation–π, metal, and halogen bond. Salt bridges, hydrogen bonds, and hydrophobic contacts are always typed, and leftover close pairs are always labelled `vdw`.
- The fast path keeps one contact per residue pair, whose parts are those that formed it on any frame (`wc` when several did). The detailed path keeps one contact per type and pair of parts, so a residue can have `mc`, `sc`, and `wc` van der Waals contacts with one ligand; pick one with `get_scores_for_contact(..., res1_part="sc", res2_part="whole")`.
- `fast=False` scores contacts as present or absent only. A sigmoid scorer is ignored with a warning.

### Ligands

Name each ligand to include it. Anything that is not protein, nucleic acid, water, or a named ligand (ions, cofactors, additives) is left out, with a warning that lists it.

```python
result = analyzer.analyze("complex.pdb", ligands=["ATP", "MG"])           # residue names
result = analyzer.analyze("complex.pdb", ligands="resname ATP and resid 401")  # one copy
result = analyzer.analyze("complex.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})  # one label for KIN

protein_only = result.without_ligands()   # same contacts, ligand contacts dropped
```

A bare string is a selection, so name one residue as a list. The networks accept `ligands=` in `add_structure`, `add_trajectory`, `from_structures`, and `ProteinPathNetwork.from_structure`, and have `without_ligands()` too.

Ligand atom roles (donors, acceptors, charged groups, rings, hydrophobic carbons, halogen-bond donors, and metal atoms) are read from the ligand's bonds and hydrogens, so every detector types ligand contacts on both the detailed and fast paths. Ligand endpoints have kind `ligand` and part `whole`.

Name a metal ion as a ligand to detect **metal coordination** (`InteractionType.METAL`): the metal within 3.0 Å of an O, S, Se, or suitable N, waters included. A ligand Cl, Br, or I bonded to carbon forms **halogen bonds** (`InteractionType.HALOGEN_BOND`).

```python
result = ContactAnalyzer().analyze("complex.pdb", ligands=["GTP", "MG"], include_waters=True)
for i in result.filter_by_type([InteractionType.METAL, InteractionType.HALOGEN_BOND]).interactions:
    print(i.to_string(), f"{i.distance:.2f}", i.metadata)
```

PyMOL scripts select ligands by number, name, and chain, so copies in different chains are drawn apart. When KINSHIP assigned missing chains, load the `_prepped.pdb` or `_prepped.pqr` file named in `result.metadata["prepped_pdb"]`.

AP-Net SAPT0 energies are separate and run only when you call `LigandInteractionAnalyzer`. Merge its contacts into a geometric result; they replace the geometric ligand–protein contacts:

```python
from kinship.ligand import LigandInteractionAnalyzer

energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="ATP")
merged = result.merge(energies.to_contact_result())
merged.get_score_channel("sapt_energy")   # kcal/mol; NaN for non-AP-Net contacts
```

See `docs/user-guide/ligands.md` for the details.

### Waters on a single structure

```python
hydrated = analyzer.analyze("protein.pdb", include_waters=True, water_shell_radius=5.0)
water_only = hydrated.water_contacts()          # contacts that involve a water
df = hydrated.to_dataframe()
df[(df.endpoint1_kind == "water") | (df.endpoint2_kind == "water")]
```

### Attaching an existing result

Attach a result to a network without detecting contacts again:

```python
from MDAnalysis import Universe

rmsd = extract_rmsd(Universe("top.prmtop", "traj.xtc"))[::10]   # traj used stride=10

kin = KINNetwork.from_result(result, name="from_contacts")
kif = KIFNetwork.from_result(traj, target_values=rmsd, name="from_contacts")
wat = WatConNetwork.from_result(hydrated, name="from_contacts")  # only if the result includes waters
```

---

## Interaction Types and Residue Parts

| Type | `InteractionType` | Name in results |
|---|---|---|
| Salt bridge | `SALT_BRIDGE` | `saltbridge` |
| Hydrogen bond | `HBOND` | `hbond` |
| Metal coordination | `METAL` | `metal` |
| Halogen bond | `HALOGEN_BOND` | `halogenbond` |
| Cation–π | `CATION_PI` | `cationpi` |
| π–π stacking | `PI_PI` | `pipi` |
| Hydrophobic | `HYDROPHOBIC` | `hydrophobic` |
| Base pairing | `BASE_PAIR` | `basepair` |
| Base stacking | `BASE_STACKING` | `basestacking` |
| Van der Waals | `VDW` | `vdw` (only when no other type was found) |

A residue pair can have several contacts of different types, for example a salt bridge and a hydrogen bond. Atoms are not part of a contact's identity.

Each side of a contact records which part of the residue is involved, and the part is part of the contact's identity:

| Part | Meaning |
|---|---|
| `mc` / `sc` | Protein main chain / side chain |
| `bb` / `su` / `bs` | Nucleotide phosphate backbone / sugar / base |
| `wc` | More than one part of the residue (van der Waals contacts) |
| `whole` | A named ligand |

Criteria and defaults for each detector: `docs/concepts/interaction-types.md`.

---

## KIN Network: Structure Comparison

`KINNetwork` compares contacts across structures (crystal forms, mutants, homologs). Without alignment, conservation is identity-based: the same endpoints (residue name, number, chain, part) and interaction type must appear in enough structures. After `align()` (or `KINNetwork.from_structures(...)`), contacts are matched by the MSA columns of their two residues, whatever the interaction type.

Waters are left out by default (`include_waters=False`). Aligned shared contacts never include them. A named ligand is not in the alignment: it is matched by its label (or residue name), so `msa_pos` is `("ligand", label)` on that side (`("ligand", label, chain)` for a copy outside the structure's main chain), and the contact is conserved whatever the ligand's residue number.

Alignment:

- **Protein.** Two structures are aligned with a pairwise BLOSUM62 alignment whose end gaps are free, so a shorter protein aligned to a longer homolog leaves the extra residues as one overhang. Three or more are aligned with MUSCLE. `aligner="muscle"` uses MUSCLE for two structures too. `aligner="structure"` uses CE structural alignment on CA atoms, for sequences too divergent to align. `kin.metadata["alignment_method"]` says which ran.
- **Nucleic acids.** DNA and RNA are aligned as their own block after the protein columns, always by sequence (NUC.4.4 pairwise for two structures, MUSCLE for more).
- **MUSCLE** is looked up as `muscle_exe=` as given, then `PATH`, then the running Python's folder (a conda environment's `bin`, even when not activated). When it is needed and missing, `align()` raises an error. Loading a saved FASTA alignment with `MSAAligner().load(...)` does not need MUSCLE, and neither does identity-based comparison.

Sequences are read with MDAnalysis, so prmtop, psf, and tpr topologies work. KIN takes MD input through `add_structure(..., trajectory=...)`; it has no `add_trajectory`.

### Example 1: Two-structure comparison

```python
kin = KINNetwork("PTP_Conformers")

kin.add_structure("CYM", topology="structures/ptp_cym.pdb")
kin.add_structure("CSP", topology="structures/ptp_csp.pdb")

conserved = kin.find_conserved_interactions(min_conservation=0.5)

print(f"Found {len(conserved)} conserved interactions")
for interaction in conserved:
    print(
        f"  {residue_id(interaction)} ↔ {residue_id(interaction, False)}: "
        f"{interaction.interaction_type} occupancy={interaction.occupancy:.2f}"
    )

print("Jaccard similarity:", kin.calculate_network_similarity("CYM", "CSP"))
missing_in_csp = kin.find_missing_interactions("CSP", min_conservation=0.5)
```

### Example 2: Multi-structure family analysis

```python
kin = KINNetwork(
    "PTP_Family",
    contact_analyzer_config={
        "interaction_types": [t for t in InteractionType if t != InteractionType.VDW],
    },
)

structures = [
    ("PTP1B", "structures/ptp1b.pdb"),
    ("TCPTP", "structures/tcptp.pdb"),
    ("PTPE", "structures/ptpe.pdb"),
]

for struct_id, pdb_file in structures:
    kin.add_structure(struct_id, topology=pdb_file)

highly_conserved = kin.find_conserved_interactions(min_conservation=0.8)
print(f"Highly conserved (80%+): {len(highly_conserved)} interactions")
print(kin.get_similarity_matrix())

identity = kin.analyze_conservation("identity")   # ConservationResult
```

`analyze_conservation` supports `"identity"` and `"spatial"` (water sites). For homologs with different numbering, align the network instead, so contacts are matched by MSA column:

```python
kin.align(chain="A")             # three structures: MUSCLE; aligner="structure" for CE
kin.alignment.msa.save("family.fasta")
# Later, reuse it (no MUSCLE needed):
# from kinship.alignment.msa import MSAAligner
# kin.align(chain="A", msa=MSAAligner().load("family.fasta"))

shared = kin.shared_contacts(min_structures=2)   # SharedContact list, MSA space
conserved_ptp1b = kin.find_conserved_interactions(0.8, structure="PTP1B")  # PTP1B numbering
rows = kin.project_to_structure("PTP1B", min_structures=2)
print(kin.summary(min_structures=2))
kin.visualize("ptp1b_conserved.pml", structure="PTP1B", min_conservation=0.8)
```

`KINNetwork.from_structures([...], names=[...], chain="A", ligands=[...])` analyzes and aligns in one step; `align=False` keeps identity matching. `kin.add_result("stateA", contact_result)` adds a result you already computed. `kin.align(selections={...})` aligns chosen residues in place of `chain`, in the order given (see `docs/user-guide/kin.md`).

### Example 3: Statistics and export

```python
stats = kin.analyze()
print(stats["n_interactions"], stats["num_conserved"])

# Per-structure contact tables
for struct_id, result in kin.results.items():
    result.to_dataframe().to_csv(f"kin_{struct_id}.csv", index=False)
    # columns: contact_id, interaction_key, endpoint1_kind, endpoint2_kind,
    #          res1_name, res1_num, res2_name, res2_num, interaction_type,
    #          res1_part, res2_part, distance, occupancy

# Aligned networks only: shared contacts, one row per MSA column pair
df = kin.to_dataframe(min_structures=2)
# columns: msa_pos1, msa_pos2, n_structures, conservation_score, dominant_type, structures
df.to_csv("kin_shared.csv", index=False)

# Aligned networks only: every contact side by side across structures
table = kin.compare(structures=["PTP1B", "TCPTP"], min_occupancy=0.0)
# columns: present_in, ligand, msa_pos1, msa_pos2, then per structure <id>, <id>_type,
#          <id>_occupancy, and type_changed
```

`kin.subtract(a, b)` works on MD topologies too: it reads coordinates from the prepped PDB/PQR written next to a topology without coordinates, and superposes structures on CA atoms matched by MSA column. See [Network differences](#network-differences).

KIN does not compute JS distance or mutual information. Those live on `KIFNetwork` or `ClassificationAnalyzer` / `RegressionAnalyzer` given `ContactResult` objects.

---

## KIF Network: Trajectory Analysis

`KIFNetwork` scores contacts along a trajectory and ranks them against a target (RMSD, distance, or two state labels). Defaults: sigmoid scoring, `include_waters=False`, `fast=True`.

`add_trajectory(topology, trajectory, target_values, target_type="continuous", **analyze_kwargs)` stores a single result under the source id `"trajectory"`. A second call **replaces** the first. Use separate `KIFNetwork` instances (or `KIFNetwork.from_result`) to compare trajectories.

`target_values` needs one value per **analyzed** frame. Slice it to match `stride`; a mismatch raises a `ValueError` when importance is calculated.

| `method` | Continuous target | Categorical target (two labels) |
|---|---|---|
| `"auto"` (default) | `"correlation"` | Jensen–Shannon distance |
| `"correlation"` | \|Pearson r\| | — |
| `"mutual_info"` / `"mi"` | Mutual information | Mutual information |
| `"js_distance"` / `"js"` / `"chisquare"` | — | Jensen–Shannon distance |

`get_top_interactions`, `calculate_residue_importance`, `importance_table`, and `visualize` use the **most recent** `calculate_importance_scores` call.

### Example 1: Continuous target (RMSD)

```python
from MDAnalysis import Universe

universe = Universe("traj/ptp_md.prmtop", "traj/ptp_md.dcd")
rmsd = extract_rmsd(universe)[::10]          # match stride=10

kif = KIFNetwork("PTP_MD")
kif.add_trajectory(
    topology="traj/ptp_md.prmtop",
    trajectory="traj/ptp_md.dcd",
    target_values=rmsd,
    target_type="continuous",
    stride=10,
)

importance = kif.calculate_importance_scores(method="correlation")
for key, score in kif.get_top_interactions(n=10):
    print(f"  {key}: {score:.4f}")
print(kif.calculate_residue_importance())     # from the correlation scores

mi = kif.calculate_importance_scores(method="mutual_info")
```

`get_top_interactions` returns `(token, score)` pairs, one per contact. Tokens are long (`protein|ARG|167|A|None::protein|THR|163|A|None::vdw::sc-sc`); `kif.contact_result.interaction_index[token].to_string()` gives a short label.

### Example 2: Importance table

`importance_table` gives a readable ranking. Overlapping contacts between the same residues (for example a salt bridge and a hydrogen bond) are merged into one row with `merge_overlapping=True` (the default); van der Waals contacts are never merged.

```python
kif.calculate_importance_scores(method="correlation")
table = kif.importance_table(n=20)
print(table[["rank", "res1_name", "res1_num", "res2_name", "res2_num",
             "interaction_type", "score", "correlation"]])
kif.importance_to_csv("kif_top50.csv", n=50)
```

Columns: `rank`, `res1_*` / `res2_*` (`name`, `num`, `chain`, `part`), `interaction_type` (e.g. `saltbridge+hbond`), `score`, `member_scores`, `correlation` (signed r, continuous targets) or `occupancy_<state>` (categorical targets), `occupancy`, and `interaction`. Merging changes only the table and `visualize`, not the scores.

Drop VDW and use detailed detectors (binary scores only on this path):

```python
kif = KIFNetwork(
    "PTP_MD",
    contact_analyzer_config={
        "interaction_types": [t for t in InteractionType if t != InteractionType.VDW],
    },
)
kif.add_trajectory("traj/ptp_md.prmtop", "traj/ptp_md.dcd", rmsd, stride=10, fast=False)
```

### Example 3: Two states in one trajectory

Classification importance requires **exactly two** classes.

```python
# 0 = closed, 1 = open; one label per analyzed frame
state_labels = np.loadtxt("analysis/states.txt")

kif = KIFNetwork("PTP_States")
kif.add_trajectory(
    "traj/ptp_states.prmtop",
    "traj/ptp_states.dcd",
    state_labels,
    target_type="categorical",
)

mi = kif.calculate_importance_scores(method="mutual_info")
js = kif.calculate_importance_scores(method="js_distance")   # last call: used below

print("State-discriminating interactions:")
for key, score in kif.get_top_interactions(n=15):
    print(f"  {key}: {score:.4f}")
print(kif.importance_table(n=15))      # with occupancy_<state> columns
```

### Example 4: Two states in separate trajectories

When each state is its own trajectory (open vs closed, apo vs bound, WT vs mutant), use `ClassificationAnalyzer`:

```python
from kinship.analysis import ClassificationAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
open_state = analyzer.analyze("traj/open.prmtop", "traj/open.dcd")
closed_state = analyzer.analyze("traj/closed.prmtop", "traj/closed.dcd")

classifier = ClassificationAnalyzer(
    results={"open": open_state, "closed": closed_state},
    class_names=["open", "closed"],
)
classifier.calc_js_distances()
for name, score in classifier.get_top_interactions(n=10, method="js_distance"):
    print(f"{name}: JS = {score:.3f}")
```

A contact missing from one state is scored 0 in every frame of that state, so both states must use the same numbering. For signed correlations and the most negatively correlated contacts, use `RegressionAnalyzer` (KIF's `"correlation"` returns |r|).

### Example 5: Compare importance across trajectories

```python
kif_wt = KIFNetwork("WT_300K")
kif_wt.add_trajectory("traj/wt_300k.prmtop", "traj/wt_300k.dcd", rmsd_wt)

kif_mut = KIFNetwork("MUT_300K")
kif_mut.add_trajectory("traj/mut_300k.prmtop", "traj/mut_300k.dcd", rmsd_mut)

comparison = pd.DataFrame({
    "WT_300K": kif_wt.calculate_importance_scores(method="correlation"),
    "MUT_300K": kif_mut.calculate_importance_scores(method="correlation"),
}).fillna(0.0)
comparison["Difference"] = (comparison["WT_300K"] - comparison["MUT_300K"]).abs()
print(comparison.sort_values("Difference", ascending=False).head(10))
```

`kif.analyze()` returns `interaction_importance`, `residue_importance`, `top_interactions`, `interaction_frequencies`, `num_frames`, and `target_type`.

---

## WatCon Network: Water-Mediated Interactions

Use `WatConNetwork` for water–water and water–macromolecule contacts. It sets `include_waters=True`. Scoring is binary unless you pass `contact_analyzer_config={"scoring": "sigmoid"}`.

`water_mode` (default `"individual"`):

- `"individual"`: keep water residue IDs.
- `"clustered"`: map waters onto density-grid sites (`WCL`) on a **trajectory**.

### Ligands and the active-region sphere

`active_region` and `tag_selection` do different jobs.

`active_region` limits which waters are analyzed on a **trajectory** (on a single structure it has no effect, and a warning says so). Pass an MDAnalysis selection, usually the ligand (`"resname ATP"`). With `active_region_only=True` (the default), only waters within `active_region_radius` (default 8 Å) of it are analyzed, in place of the water shell. Protein, nucleic-acid, and named-ligand contacts with each other are not limited: they cover the whole system. Name the ligand in `ligands=` as well; otherwise it only sets the sphere, its own contacts are left out, and a warning says so.

`active_region_com=True` centers that sphere on the reference center of mass from frame 0, fixed for the whole run. Leave it false to follow the reference atoms with `sphzone`.

Without an active region, `water_shell_radius` (default 8.0 Å) keeps waters within that distance of any protein, nucleic-acid, or named-ligand atom, re-evaluated on every frame. Pass `None` for every water.

`WatConNetwork.add_structure` and `add_trajectory` keep every contact by default. Pass `water_contacts_only=True` to keep only contacts that involve a water or water site. In the PyMOL scripts, water contacts are in their own `Water_Interactions` group, so they can be toggled separately from `Solute_Interactions`.

`tag_selection` (on `add_structure`) does not change what is calculated. After contacts exist, it tags ones whose macromolecule residue falls in that selection so summaries can filter them with `selection="active_region"`.

### Clustered water sites

In clustered mode the ligand is solute, not water. Water–ligand and water–water pairs are scored like any other contact, then moved onto the `WCL` sites those waters were assigned to. A water–water pair becomes one `WCL`–`WCL` contact when the two waters sit at different sites. Protein–ligand and protein–protein contacts are kept as in individual mode (unless `water_contacts_only=True`). Contact score is occupancy (fraction of frames).

There is no maximum site count. Fewer peaks survive a higher `site_density_threshold` (default 1.0, bulk water on the DX scale). `site_grid_spacing` (default 0.5 Å) sets the grid spacing, and `site_cutoff` (1.5 Å) the distance at which a water is assigned to a site. Set `water_model` to your water model (a warning reminds you when it is left at `"TIP3P"`). Clustered mode writes `water_density.dx`, `water_density.pdb`, and `water_density_aligned.pdb` into the working directory; load the aligned PDB in PyMOL. `site_output=None` writes nothing. These are options of `add_trajectory` and `ContactAnalyzer.analyze`.

The fast path refuses more than `MAX_WATER_MOLECULES` (8200) waters in one frame. Raise that in `kinship/core/constants.py`, or use `active_region=` or a smaller `water_shell_radius`. The same file holds `MIN_MEAN_CONTACT_SCORE` (0.1), the mean score below which a contact is dropped.

```python
universe = Universe("system.prmtop", "traj.dcd")
labels = np.zeros(len(universe.trajectory))      # placeholder target, one per frame

watcon = WatConNetwork("active_site_waters")
watcon.add_trajectory(
    topology="system.prmtop",
    trajectory="traj.dcd",
    target_values=labels,
    water_mode="clustered",
    ligands=["ATP"],
    active_region="resname ATP",
    active_region_radius=8.0,
    site_density_threshold=1.0,
    site_grid_spacing=0.5,
)
```

`add_trajectory` checks the frame count against `target_values` after the contact analysis and raises a `ValueError` if they differ.

### Conserved crystal waters

Static conservation does not cluster per PDB. `analyze_spatial_conservation()` superposes every structure onto the first added one (on CA atoms, paired by residue number when the structures share numbering, otherwise by sequence alignment), then runs **HDBSCAN on all water coordinates together**. Pass `transforms=` to override the superposition. `match_residues=True` (the default) names edge residues by the reference structure's residues.

`min_samples` (default **10**) is the minimum number of pooled waters in a site. One structure usually gives one water per site, so **with fewer than about 10 structures, lower `min_samples`** (to at most the number of structures), or no sites are found and the results are empty without an error.

`min_conservation` means different things on different methods:

- `analyze_spatial_conservation(min_conservation=...)` filters `conserved_edges` only; it never filters `sites`.
- `find_conserved_water_sites(min_conservation=...)` filters sites by the fraction of structures with a water there.

Crystal `WaterSite.occupancy` is the **fraction of PDBs** in that HDBSCAN site. Trajectory density occupancy is the **fraction of frames** with a water at that grid maximum. `analyze_spatial_conservation()` skips the `"trajectory"` source; do not use it to rank MD sites.

### Example 1: Rank conserved crystal waters (HDBSCAN)

```python
from kinship.watcon import WatConNetwork
from kinship.water.coordinates import export_sites_to_pdb

watcon = WatConNetwork("xtal_waters")
watcon.add_structure("form_a", topology="form_a.pdb")
watcon.add_structure("form_b", topology="form_b.pdb")
watcon.add_structure("form_c", topology="form_c.pdb")

spatial = watcon.analyze_spatial_conservation(min_samples=3)

ranked = sorted(spatial.sites.values(), key=lambda site: site.occupancy, reverse=True)
for site in ranked:
    print(site.site_id, site.occupancy, site.center)

conserved = watcon.find_conserved_water_sites(min_conservation=0.5, min_samples=3)
export_sites_to_pdb(ranked, "conserved_sites.pdb")  # B-factor = occupancy
print(spatial.sites_dataframe().sort_values("occupancy", ascending=False))
```

`watcon.shared_sites` is the same dict as `spatial.sites`. On MD snapshots, check `site.radius` and `site.metadata["size"]`: a full water shell gives large, meaningless clusters.

### Example 2: Rank trajectory density sites by frame occupancy

`water_mode="clustered"` builds density-grid sites (`WCL`). Site occupancy (fraction of frames a water sits at that maximum) comes from `compute_density_sites`. `add_trajectory` also stores clustered **contacts**; their occupancies are "fraction of frames the contact is on", which is not the same number.

**Sites only**

```python
from MDAnalysis import Universe
from kinship.water.density import compute_density_sites
from kinship.water.coordinates import export_sites_to_pdb

universe = Universe("system.prmtop", "traj.dcd")
result = compute_density_sites(
    universe,
    site_density_threshold=1.0,
    site_grid_spacing=0.5,
)

ranked = sorted(result.sites.values(), key=lambda site: site.occupancy, reverse=True)
for site in ranked:
    print(site.site_id, site.occupancy, site.center)

export_sites_to_pdb(ranked, "traj_sites.pdb")
```

**Network plus clustered contacts** (`add_trajectory` still requires `target_values` matching the analyzed frame count)

```python
watcon = WatConNetwork("md_waters")
watcon.add_trajectory(
    topology="system.prmtop",
    trajectory="traj.dcd",
    target_values=np.zeros(len(universe.trajectory)),
    water_mode="clustered",
)

contacts = watcon.trajectory_result.get_occupancies()
for key, occupancy in sorted(contacts.items(), key=lambda item: item[1], reverse=True):
    print(key, occupancy)
```

### Example 3: Water network summary and spatial conservation

```python
watcon = WatConNetwork("PTP_Waters")

watcon.add_structure("PTP_A", topology="structures/ptp_a.pdb")
watcon.add_structure("PTP_B", topology="structures/ptp_b.pdb")
watcon.add_structure("PTP_C", topology="structures/ptp_c.pdb")

summary = watcon.summarize_water_network()
print(summary.interaction_counts)
print(summary.graph_density)
print(summary.to_dataframe().head())

spatial = watcon.analyze_spatial_conservation(
    site_cutoff=1.5,
    min_conservation=0.5,       # filters conserved_edges
    local_density_radius=6.0,
    min_samples=3,
)
print(spatial.sites_dataframe().head())
print(spatial.edges_dataframe().head())
print(spatial.commonality_dataframe())

conserved_sites = watcon.find_conserved_water_sites(min_conservation=0.5, min_samples=3)
conserved_edges = watcon.find_conserved_water_interactions(min_conservation=0.5, min_samples=3)
# conserved_edges is a tuple of edge keys (site/residue identities), not Interaction objects
print(f"Conserved sites: {len(conserved_sites)}")
print(f"Conserved water edges: {len(conserved_edges)}")
```

Tag an active region and summarize only those water–protein contacts:

```python
watcon.add_structure(
    "active-site",
    topology="system.pdb",
    water_mode="individual",
    tag_selection="protein and around 8 (resid 42)",
)
print(watcon.summarize_water_network("active_region").interaction_counts)
```

`summarize_water_network`, `get_water_interaction_counts`, and `get_per_residue_hydration` all take `selection="all"`, `"active_region"`, or `"not_active_region"`.

### Example 4: Water importance along a trajectory

`calculate_water_importance_scores` ranks **water interaction** columns against the target. Call `add_trajectory` first.

| `method` | Continuous target | Categorical target (two labels) |
|---|---|---|
| `"auto"` (default) | **Mutual information** | Jensen–Shannon distance |
| `"correlation"` | **Signed** Pearson r | — |
| `"mutual_info"` | Mutual information | Mutual information |
| `"js_distance"` | — | Jensen–Shannon distance |

`"auto"` means mutual information here, unlike KIF, and `"correlation"` keeps its sign, so sort by absolute value to rank.

```python
universe = Universe("traj/ptp_water.prmtop", "traj/ptp_water.dcd")
rmsd_values = extract_rmsd(universe)

watcon = WatConNetwork("PTP_WaterDynamics")
watcon.add_trajectory(
    topology="traj/ptp_water.prmtop",
    trajectory="traj/ptp_water.dcd",
    target_values=rmsd_values,
    target_type="continuous",
    water_mode="individual",
)

importance = watcon.calculate_water_importance_scores(method="mutual_info")
for i, (key, score) in enumerate(
    sorted(importance.items(), key=lambda item: item[1], reverse=True)[:15],
    start=1,
):
    print(f"  {i}. {key}: {score:.4f}")

print(watcon.importance_table(n=20))
watcon.visualize("results/top_waters.pml", top_n=20)

stats = watcon.analyze()
print(stats["water_interaction_counts"])
```

Two states in one trajectory:

```python
states = WatConNetwork("states")
states.add_trajectory(
    "traj/ptp_water.prmtop", "traj/ptp_water.dcd",
    target_values=state_labels, target_type="categorical",
    ligands=["LIG"], active_region="resname LIG",
)
js = states.calculate_water_importance_scores()   # JS distance
```

### Example 5: Two-angle water geometry

```python
geometry = watcon.classify_water_geometry(
    reference1=np.array([10.0, 2.0, 1.0]),
    reference2=np.array([-4.0, 8.0, 3.0]),
)
clusters = watcon.classify_water_geometry(
    reference1=np.array([10.0, 2.0, 1.0]),
    reference2=np.array([-4.0, 8.0, 3.0]),
    cluster=True,
    method="dbscan",
    eps=10.0,
    min_samples=3,
)
```

---

## Protein Path Network (PPN): Communication to a Site

`ProteinPathNetwork` finds the residues that carry communication from distal parts of a protein to a functional site, such as an active site or a ligand pocket. It joins non-covalent contacts and peptide bonds into one residue graph, so a path can follow the chain as well as cross through space. You name the site; every other residue is scored by the share of shortest paths from distal residues into that site that pass through it, compared with random sites, and labelled a hub, a bottleneck, or both.

### What is on the graph

| Piece | Source |
|---|---|
| Nodes | Every protein residue in the topology, plus each ligand named with `ligands=`. Waters and water sites are not included. |
| Contact edges | Protein–protein contacts (and contacts with named ligands) with occupancy at least `min_occupancy` (default 0), or conservation at least `min_conservation` for a KIN network |
| Covalent edges | Peptide bonds, found as a C–N distance within `peptide_cutoff` (2.0 Å), not from consecutive residue numbers, so a chain break stays unconnected. `include_disulfides=True` adds cysteine SG–SG links within 2.5 Å. |

`exclude_types=("vdw",)` drops van der Waals and generic contacts before the graph is built. Residues are named `NAME-NUMBER-CHAIN`.

### Example 1: Single structure

```python
from kinship import ProteinPathNetwork

network = ProteinPathNetwork.from_structure("protein.pdb")

site = [13, 88, 123, 156, 167]       # residue numbers, node ids, or (chain, number)
profile = network.communication_profile(site, n_null=100, seed=0)
print(profile[profile["role"] != "other"].head(10))

for path in network.communication_paths(site, top_n=5):
    print(" -> ".join(path))

network.visualize("site", sinks=site, profile=profile, top_n=10)
```

A bare residue number matches that residue in **every chain**: on a homodimer, `sinks=[99]` names two sinks. Use `("A", 99)` or a node id such as `"LYS-99-A"` for one.

When no contacts are passed, `from_structure` runs `ContactAnalyzer(scoring="binary").analyze(...)`; extra keywords such as `stride`, `n_jobs`, or `first_res` go to that analysis. Pass `[]` as the contacts for a graph of peptide bonds only. On a single structure every contact has occupancy 1, so every edge has length 1 and scores count steps.

### Example 2: Trajectory with motion correlation

On a trajectory, contact occupancy sets the edge lengths. Residue motion correlation is added only when you call `add_motion_correlation` (or `set_motion_correlation`); passing `trajectory=` does not add it.

```python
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

Reload a saved matrix instead of reading the trajectory again with `network.set_motion_correlation(pd.read_csv("correlation.csv", index_col=0))`; `set_motion_correlation(None)` goes back to occupancy-only lengths. A network built with `from_kin`, `from_network`, or from saved contacts without `trajectory=` needs `add_motion_correlation(trajectory=...)`.

To reuse contacts you already computed, pass them as the second argument; the trajectory is then used only for motion correlation. Use **binary** scoring for those contacts so occupancy is the fraction of frames:

```python
contacts = ContactAnalyzer(scoring="binary").analyze("protein.prmtop", "trajectory.dcd", n_jobs=4)
contacts.save("contacts.h5")

network = ProteinPathNetwork.from_structure(
    "protein.prmtop",
    ContactResult.load("contacts.h5"),
    trajectory="trajectory.dcd",
    min_occupancy=0.25,
)
```

Contact options such as `stride` raise a `TypeError` when contacts are passed.

Pass the same `tolerance` and `weighted` values to `communication_profile`, `communication_paths`, and `visualize`.

### How the score works

- **Edge lengths.** A contact edge has length `1 - ln(occupancy)`; a peptide bond has length 1. After `add_motion_correlation`, every edge has length `1 - ln(occupancy * |C_ij|)`, where `C_ij` is the Pearson correlation of Cα fluctuations (`method="mi"` uses the generalized correlation of Lange & Grubmüller instead). `weighted=False` counts steps.
- **Sources and sinks.** The site residues are the sinks. Every other protein residue is a source, weighted by its distance to the nearest sink divided by the largest such distance, so distal residues count most.
- **Score.** `betweenness_st` is the weighted fraction of source-to-sink shortest paths through a residue (Brandes, 2008). Tied paths share the credit. With `tolerance`, near-shortest steps count too.
- **Null model.** Each residue is scored against `n_null` random sink sets of the same size. `null="random"` draws them uniformly; `null="compact"` takes the residues nearest a random center, closer to the shape of a real site.
- **Baseline and excess.** `null_median` is the residue's median score over the random sets. `excess = betweenness_st - null_median` is the traffic it carries because the sinks are these residues.
- **Significance.** `p` is the fraction of random sets, counting the observed one, in which the residue scores at least `betweenness_st`. The smallest possible `p` is `1 / (n_null + 1)`, so use at least 100 random sets before reading `p < 0.05`, and rank strong residues by `excess`.
- **Roles** (Yu et al., 2007). A hub has contact degree in the top 20% (`hub_quantile=0.8`). A bottleneck has `p < alpha` (0.05); with `n_null=0` it is in the top 20% of non-sink scores instead. Roles are `hub_bottleneck`, `bottleneck`, `hub`, `sink`, and `other`.

### Output

`communication_profile` returns one row per protein residue, sorted by `betweenness_st`:

| Column | Meaning |
|---|---|
| `node_id` | Residue as `NAME-NUMBER-CHAIN` |
| `class` | Edge types on the residue: `contact_only`, `covalent_only`, `both`, or `isolated` |
| `degree`, `contact_degree` | Neighbors over all edges, and over contact edges only |
| `dist_to_sink` | Weighted distance to the nearest sink (`inf` when unreachable) |
| `source_weight` | Weight of the residue as a source, 0 to 1 |
| `betweenness_st` | Weighted fraction of source-to-sink paths through the residue |
| `null_median` | Median `betweenness_st` over random sink sets (NaN when `n_null=0`) |
| `excess` | `betweenness_st - null_median` (NaN when `n_null=0`) |
| `p` | Rank p-value against the random sets (NaN when `n_null=0`) |
| `role` | `hub_bottleneck`, `bottleneck`, `hub`, `sink`, or `other` |

Reading the profile:

| | Small `excess` | Large `excess` |
|---|---|---|
| **High `null_median`** | Generic conduit: central in general, not to this site | Central and site-specific |
| **Low `null_median`** | Not involved | Site-specific gateway |

Residues next to the site usually score high because every path must enter through them. Significant residues two or more steps away, and residues that stay significant with `null="compact"`, are the stronger results. Compare `excess` only between runs that used the same null.

`communication_paths(site, top_n=10, path_mode=...)` returns source-to-sink paths as lists of node ids:

| `path_mode` | Paths |
|---|---|
| `"traffic"` (default) | The paths carrying the most traffic, each adding the most not yet covered. A sink with little traffic may get no path. |
| `"every_sink"` | As `"traffic"`, but every reachable sink first gets its highest-traffic path |
| `"distal"` | One path from each of the `top_n` residues farthest from the site to its nearest sink |

### Several sinks

List only the functional site itself as sinks. A sink is never a source, so listing a residue you suspect is on the pathway removes the paths that start there and scores it as a sink instead of a possible bottleneck. Every source sends paths to every sink, so each listed sink draws its own share of traffic. A ligand is one sink however many residues it touches. For **separate sites** (for example the two active sites of a homodimer), run one profile per site, or list the same number of sinks at each.

### Paths between two residues (`pairs`)

To ask how two specific residues connect, use pairs instead of sinks. No roles are assigned in this mode.

```python
from itertools import combinations, product

routes = network.get_shortest_paths("DHA", 348, within=0.1, n_paths=5)
print(routes[["path", "hops", "length", "length_excess", "coverage"]])

network.visualize("routes", pairs=[("DHA", 348), (99, 415)], within=0.1, n_paths=5)
network.visualize("within", pairs=combinations([16, 60, 122], 2))       # every pair in one set
network.visualize("between", pairs=product(["DHA", 99], [348, 415]))     # one set to another
```

Each end must name exactly one node. The first path is the shortest; the rest are representative paths up to `within` (10%) longer, chosen to cover distinct routes. `coverage` is the share of all near-shortest edge usage covered so far.

### From a KIN network

Build the graph from contacts conserved across structures instead of from occupancy:

```python
kin = KINNetwork("family")
kin.add_structure("homolog1", topology="homolog1.pdb")
kin.add_structure("homolog2", topology="homolog2.pdb")

paths = ProteinPathNetwork.from_kin(kin, topology="homolog1.pdb", min_conservation=0.8)
print(paths.get_CPL(calculate_path="largest"))
```

`min_conservation` defaults to the KIN's `conserved_threshold`. For an aligned KIN, pass `structure=` to number contacts for another structure. `from_network(network, topology, score="occupancy", min_score=...)` works with KIN or KIF networks.

### Ligand nodes

```python
gtpase = ProteinPathNetwork.from_structure("complex.pdb", ligands=["GTP", "MG"])
by_ligand = gtpase.communication_profile(sinks=["GTP"], n_null=100, seed=0)   # or "GTP-179-A"
```

Each named ligand is one node. Paths may pass through it and it can be a sink or a pair end, but it is never ranked: `rank_nodes()` and `communication_profile()` have no ligand rows and PyMOL draws no ligand spheres. Random sink sets are drawn from protein residues only, so for p-values consider using the ligand's contact residues as the sinks instead.

### Graph measures

```python
print(gtpase.get_CPL(calculate_path="largest"))
print(gtpase.get_shortest_path("SER-16-A", "ASP-122-A"))
classes = gtpase.classify_nodes()        # isolated | covalent_only | contact_only | both
ranked = gtpase.rank_nodes(metrics=("degree", "betweenness"))
graph = gtpase.to_networkx()             # edges carry edge_kind, occupancy, length
```

`rank_nodes` is unweighted (it ignores occupancy and motion correlation) and assigns no roles; use `communication_profile` for site-directed scores. The `to_networkx()` graphs of KIN and KIF networks are contact-only; the PPN graph includes peptide bonds.

### PPN PyMOL output

`visualize` has three modes, and an option the chosen mode does not use raises a `TypeError` (e.g. `pairs=` with `sinks=`, or `n_null` with `profile=`):

| Call | Files in `visualization/` |
|---|---|
| `visualize("site", sinks=..., profile=...)` | `site_communication_interactions.pml` (one hidden group per path, `path_0001` onward; show with `enable path_0001`), `site_betweenness_st_residues.pml`, `site_contact_degree_residues.pml`, and `site_excess_residues.pml` when the profile has a null model |
| `visualize("routes", pairs=[...])` | `routes_pairs_interactions.pml`, with groups `pair_01_path_1` onward and a gray `pair_01_corridor` under `All_Pair_Paths`; show one with `enable pair_01_*`. No sphere file. |
| `visualize("network.pml")` | Every graph contact as dashes, plus spheres sized by betweenness and by degree |

Spheres are colored by role: hub–bottleneck coral, bottleneck purple, hub teal, sink black, other gray. Each role has a selection such as `bottleneck_residues`. Peptide steps are black dashes. Without `profile=`, `visualize(sinks=...)` computes roles with `n_null=0`, so pass the profile to make PyMOL agree with the table.

Full details: `docs/user-guide/protein-path.md`. Score derivations: `docs/development/protein-path-scores.md`.

---

## Combined Analyses

Keep macromolecule conservation/importance on KIN/KIF and hydration on WatCon. Compare residue sets after the fact.

### Example 1: Protein conservation plus water conservation

```python
kin = KINNetwork("PTP_Structures")
kin.add_structure("Form_A", topology="ptp_a.pdb")
kin.add_structure("Form_B", topology="ptp_b.pdb")
protein_conserved = kin.find_conserved_interactions(min_conservation=0.5)

watcon = WatConNetwork("PTP_Waters")
watcon.add_structure("Form_A", topology="ptp_a.pdb")
watcon.add_structure("Form_B", topology="ptp_b.pdb")
spatial = watcon.analyze_spatial_conservation(min_conservation=0.5, min_samples=2)

print(f"Protein-protein conserved: {len(protein_conserved)}")
print(f"Conserved water edges: {len(spatial.conserved_edges)}")

protein_residues = {
    residue_id(interaction)
    for interaction in protein_conserved
} | {
    residue_id(interaction, False)
    for interaction in protein_conserved
}

hydrated = watcon.get_per_residue_hydration()
overlap = protein_residues & set(hydrated)
print(f"Conserved protein residues that also have water contacts: {len(overlap)}")
```

### Example 2: Static ensemble plus trajectory importance

KIF importance is keyed by `interaction.key.to_token()`. Static KIN (detailed detectors) and fast-trajectory KIF can type the same pair differently, so a token missing from the KIF scores is "not matched", not "unimportant". Use `fast=False` on the KIF side if you need the same typing.

```python
kin = KINNetwork("PTP_Ensemble")
for struct_id, pdb in [
    ("snap_1", "snapshots/frame_1.pdb"),
    ("snap_2", "snapshots/frame_2.pdb"),
    ("snap_3", "snapshots/frame_3.pdb"),
]:
    kin.add_structure(struct_id, topology=pdb)

snapshot_conserved = kin.find_conserved_interactions(min_conservation=0.7)

universe = Universe("traj/ptp.prmtop", "traj/ptp.dcd")
rmsd_values = extract_rmsd(universe)

kif = KIFNetwork("PTP_Dynamics")
kif.add_trajectory("traj/ptp.prmtop", "traj/ptp.dcd", rmsd_values)
trajectory_important = kif.calculate_importance_scores()

print("Conserved snapshot interactions ranked by trajectory importance:")
for interaction in snapshot_conserved:
    token = interaction.key.to_token()
    score = trajectory_important.get(token)
    if score is not None:
        print(f"  {token}: {score:.4f}")
```

### Example 3: One trajectory, several targets

Analyze contacts once, then attach different CVs. Do not call `add_trajectory` repeatedly on the same `KIFNetwork` if you still need the previous target.

```python
from MDAnalysis import Universe
from kinship.analysis.collective_variables import (
    extract_distance,
    extract_radius_of_gyration,
    extract_rmsd,
)

universe = Universe("traj/ptp_md.prmtop", "traj/ptp_md.dcd")
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("traj/ptp_md.prmtop", "traj/ptp_md.dcd")   # no stride: CVs match

rmsd = extract_rmsd(universe)
rg = extract_radius_of_gyration(universe)
dist = extract_distance(universe, "resid 10 and name CA", "resid 50 and name CA")

kif_rmsd = KIFNetwork.from_result(result, target_values=rmsd, name="RMSD")
kif_rg = KIFNetwork.from_result(result, target_values=rg, name="Rg")
kif_dist = KIFNetwork.from_result(result, target_values=dist, name="Distance")

comparison_df = pd.DataFrame({
    "RMSD": kif_rmsd.calculate_importance_scores(method="correlation"),
    "Rg": kif_rg.calculate_importance_scores(method="correlation"),
    "Res_Distance": kif_dist.calculate_importance_scores(method="correlation"),
}).fillna(0.0)

universal = comparison_df[(comparison_df > 0.5).all(axis=1)]
print(f"Interactions important for all metrics: {len(universal)}")
```

### Example 4: Conserved contacts on the communication paths

```python
kin = KINNetwork.from_structures(["prot1.pdb", "prot2.pdb", "prot3.pdb"], chain="A")
ppn = ProteinPathNetwork.from_kin(kin, topology="prot1.pdb", min_conservation=0.8)
profile = ppn.communication_profile([13, 88, 123], n_null=100, seed=0)
print(profile[profile["role"].isin(["bottleneck", "hub_bottleneck"])])
```

---

## PyMOL Visualization

Load the structure in PyMOL (the `_prepped.pdb` if KINSHIP assigned chains), then run the scripts. Each `visualize` call writes into a `visualization` directory next to the path you pass, and returns the list of files. Every call writes an `*_interactions.pml` dash script and `*_residues.pml` sphere script(s). The score is in the filename and the first line of the script, so KIF importance, KIN conservation, WatCon occupancy, and WatCon importance do not overwrite each other. For `kin.visualize("results/kin_conserved.pml")` the dashes are `results/visualization/kin_conserved_kin_conservation_interactions.pml`.

Colors follow interaction type; dash radius follows the score. Protein anchors use CA, waters use O, nucleic acids use C4', ligands use the contact atom (or a `lig_*` pseudoatom), and `WCL` sites use a pseudoatom. `ligand_color_by` sets how ligand contacts are colored.

### Conserved interactions (KIN)

```python
kin = KINNetwork("PTP")
kin.add_structure("Form_A", topology="ptp_a.pdb")
kin.add_structure("Form_B", topology="ptp_b.pdb")

kin.visualize("ptp_conserved.pml", min_conservation=0.5, color_by_type=True)
```

An aligned KIN network needs `structure=` (the structure whose numbering is drawn) and raises a `ValueError` without it.

### Trajectory importance (KIF)

```python
kif.visualize("ptp_importance.pml", top_n=20, merge_overlapping=True)
```

KIF draws the top-N rows of `importance_table`, so a merged row draws several dashes. Spheres are sized by residue importance. Unknown keyword arguments raise a `TypeError`.

### Water network (WatCon)

```python
watcon.visualize("ptp_waters.pml", min_score=0.0, top_n=None, color_by_type=True)
```

After `calculate_water_importance_scores()`, water contacts are sized by importance (solute contacts keep occupancy) and the files are named `*_watcon_importance_*` instead of `*_watcon_occupancy_*`. On a WatCon network with several structures, `visualize()` draws every structure's waters on one model, so prefer one structure per network for drawing.

### Protein paths (PPN)

See [PPN PyMOL output](#ppn-pymol-output).

---

## Saving and Loading

```python
from kinship import ContactResult

result.save("contacts.h5")               # .h5/.hdf5 (needs h5py), .pkl, or .json
result = ContactResult.load("contacts.h5")
result.save("contacts.dat", format="json")   # other extensions: pass format=

kif.importance_to_csv("kif_importance.csv")
profile.to_csv("communication.csv", index=False)
```

Results from the original KIN and KIF can be read with `load_kin_pdb`, `load_kin_md`, `load_kif`, and `load_legacy` from `kinship.contacts`. See `docs/user-guide/saving-loading.md`.

---

## Advanced Features

### Custom interaction types

```python
from kinship import InteractionType

no_vdw = [t for t in InteractionType if t != InteractionType.VDW]
kin = KINNetwork("no_vdw", contact_analyzer_config={"interaction_types": no_vdw})
kif = KIFNetwork("no_vdw", contact_analyzer_config={"interaction_types": no_vdw})

# Or list only the types you want (anything left out is switched off,
# including METAL, HALOGEN_BOND, BASE_PAIR, and BASE_STACKING):
polar = [InteractionType.HBOND, InteractionType.SALT_BRIDGE, InteractionType.METAL]
```

### Filter after detection

```python
protein = [
    interaction
    for interaction in kin.interactions
    if not interaction.endpoint1.is_water and not interaction.endpoint2.is_water
]
hbonds = kin.get_interactions(interaction_type=InteractionType.HBOND, min_frequency=0.7)

active_site = [
    interaction
    for interaction in kin.interactions
    if any(
        50 <= endpoint.number <= 150
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if isinstance(endpoint.number, int)
    )
]
```

### Collective variables

```python
from kinship.analysis.collective_variables import (
    extract_rmsd,
    extract_distance,
    extract_angle,
    extract_dihedral,
    extract_radius_of_gyration,
    extract_custom,
    normalize_cv,
)
from MDAnalysis import Universe

u = Universe("top.prmtop", "traj.xtc")
rmsd = extract_rmsd(u, selection="protein and name CA")[::10]   # for stride=10
scaled = normalize_cv(rmsd, method="minmax")                     # or "zscore"
```

Every `extract_*` function returns one value per trajectory frame. Target arrays must have one value per **analyzed** frame, so slice with `[::stride]`.

### Network differences

`subtract_networks`, `add_networks`, `intersect_networks`, and `symmetric_difference` accept a `ContactResult`, a `KINNetwork`, a `KIFNetwork`, a `WatConNetwork`, a list of `Interaction` objects, or a list of those. The same contact is the same endpoint identity and interaction type, so a water and a protein residue that share a residue number stay distinct. `match_type=False` ignores the interaction type.

```python
from kinship.visualization import subtract_networks

only_in_kin = subtract_networks(kin, watcon, name_a="KIN", name_b="WatCon")
print(only_in_kin.summary())
only_in_kin.visualize("only_in_kin.pml")
```

A list of `(res1, res2, type)` tuples matches on residue number only, and mixing one in makes every operand match by number.

A water cluster and an individual water are the same contact when their coordinates are within `site_cutoff` (default 1.5 Å). The protein partner still matches by residue identity. If both networks have structure files, the second is superimposed on the first before that distance is measured.

Homologs in an aligned `KINNetwork` use MSA columns instead. Both structures have to be in the same aligned network:

```python
kin = KINNetwork.from_structures(["prot1.pdb", "prot2.pdb", "prot3.pdb"], chain="A")
only_in_prot1 = kin.subtract("prot1", "prot2")
only_in_prot1.visualize("only_in_prot1.pml")

in_1_and_2_not_3 = kin.subtract(["prot1", "prot2"], "prot3")   # lists of structure IDs
```

`msa_pos1` and `msa_pos2` are the alignment columns. `res1` and `res2` are residue numbers in `prot1`, which is the structure to load with `only_in_prot1.pml`. A water partner is compared by coordinate after superposition, not by its residue number, so a cluster and an individual water at the same place cancel.

Contacts are detected with hard cutoffs, so a contact can be "missing" from `prot2` only because the same residues sit a few hundredths of an Å past the cutoff there. Each subtracted protein contact also reports `b_distance`, the closest distance between the residues on the same MSA columns in `prot2`, measured over the atoms the detector uses. `b_structure` names the structure it came from. Both are `None` without a structure file, at an alignment gap, or for ligand contacts. `tolerance=` (Å) drops van der Waals and hydrophobic contacts whose `b_distance` is within the detector cutoff plus `tolerance`. Hydrogen bonds, salt bridges, and aromatic contacts also depend on angles or chemistry and are never dropped:

```python
df = kin.subtract("prot1", "prot2").to_dataframe()
print(df[["res1", "res2", "type", "distance", "b_distance"]].sort_values("b_distance"))

only_in_prot1 = kin.subtract("prot1", "prot2", tolerance=0.5)
```

**Protonate every structure the same way.** A hydrogen bond needs a donor–hydrogen–acceptor angle within 45° of linear, so it depends on where the hydrogens were placed. Structures protonated with different tools (for example AMBER `tleap` and `reduce`) can differ by 20–30° at the same heavy-atom geometry. The same contact is then a hydrogen bond in one structure and a van der Waals contact in the other, and `subtract` reports it as a difference.

### Custom residue names

To add a nonstandard amino acid, edit one file: `kinship/chemistry/custom_residues.py`. Add one `CustomResidue(...)` per residue name to `CUSTOM_RESIDUES`. Its docstring lists every field and gives examples. Nothing else needs to be edited. Two cases need no edits at all: a water name (pass `water_names` to `analyze()` with `include_waters=True`), and a ligand (name it in `ligands=`; its atom roles are read from the structure). Protonation-state names from AMBER, CHARMM, and GROMACS (`HID`/`HIE`/`HIP`, `HSD`/`HSE`/`HSP`, `LYSH`, `LYSN`, `CYSH`, `CYS2`, `ASPH`, `GLUH`, `HISA`/`HISB`/`HISD`/`HISE`/`HISH`, and others), phosphoresidues (`SEP`, `TPO`, `PTR`, `CSP`), and `MSE` are already registered.

```python
from kinship.chemistry import CustomResidue

CUSTOM_RESIDUES = [
    # Same atom names and chemistry as a built-in residue: copy it.
    CustomResidue("NLE", one_letter="L", like="LEU"),

    # New chemistry: list the atoms for each role.
    CustomResidue(
        "ALY",                           # N6-acetyllysine
        one_letter="K",
        hbond_donors={"NZ": ["HZ"]},     # donor -> its hydrogens
        hbond_acceptors="OH",
        hydrophobic=True,
    ),
]
```

Each listed name is then protein everywhere: endpoints record it as protein; contact analysis, ProteinPath, alignment, and sequence separation include it; sequences and MSAs use its `one_letter`; and the detectors type its contacts from the listed atoms. A field left unset is copied from `like=`, and an empty value (`""`, `[]`, `{}`, `False`) removes that role. To change a built-in residue, for example to treat every `HIS` as `HIP`, add `replace=True`.

| Field | Interaction |
|-------|-------------|
| `salt_bridge_positive`, `salt_bridge_negative` | Salt bridge |
| `hbond_donors`, `hbond_acceptors` | Hydrogen bond (backbone N–H and O are already included) |
| `aromatic_rings` (three atoms per ring) | π–π, and the ring side of cation–π |
| `cation_atom` | Cation side of cation–π |
| `hydrophobic` | Hydrophobic (side-chain carbons) |

Mistakes fail when KINSHIP is imported: a name listed twice, a name KINSHIP already defines (without `replace=True`), an unknown `like=`, or a malformed field. When the analysis runs, KINSHIP warns about a custom residue that lacks a backbone atom (`N`, `CA`, `C`, `O`) or a heavy atom named in its entry.

Single structures and `fast=False` trajectories use every field. Fast trajectories label salt bridges, hydrophobic contacts, π–π, and cation–π from the same entries, but take hydrogen bonds from MDAnalysis geometry instead of `hbond_donors` and `hbond_acceptors`.

For a nucleotide, register a `ResidueChemistry` on `DEFAULT_CHEMISTRY` in `registry.py`; `_nucleotide()` there builds one from the base donors (with their hydrogen names), base acceptors, and ring atoms, and adds the sugar-phosphate backbone roles. Every detector reads it: base pairing and base stacking for nucleotide pairs, and hydrogen bonds, phosphate salt bridges, π stacking, and hydrophobic contacts for protein–nucleic acid pairs.

`custom_residues.py` is part of the package source, so a later KINSHIP update can conflict with your entries. Keep a copy of your list.

---

## Tips and Best Practices

### Choosing an analysis

| Scenario | Use |
|----------|-----|
| Compare static structures (same numbering) | `KINNetwork` |
| Contacts conserved across homologs | `KINNetwork.from_structures` / `align()` |
| Contacts that track RMSD / distance | `KIFNetwork` |
| Two states labelled in one trajectory | `KIFNetwork(target_type="categorical")` |
| Two states in separate trajectories | `ClassificationAnalyzer` |
| Water sites, hydration graphs | `WatConNetwork` |
| Water contacts vs a CV or two states | `WatConNetwork.calculate_water_importance_scores` |
| Residues relaying communication to a site | `ProteinPathNetwork.communication_profile` |
| How two residues connect | `ProteinPathNetwork.get_shortest_paths` / `visualize(pairs=...)` |
| What changed between networks | `subtract_networks` / `kin.subtract` |

### Water mode (WatCon only)

```python
# Individual residue IDs: one structure or one trajectory (charged topology for the fast path)
md = WatConNetwork("md")
md.add_structure("md", topology="system.prmtop", trajectory="traj.dcd", water_mode="individual")

# Static conservation: add PDBs, then HDBSCAN all waters together
xtal = WatConNetwork("xtal")
xtal.add_structure("xtal_a", topology="form_a.pdb")
xtal.add_structure("xtal_b", topology="form_b.pdb")
xtal.analyze_spatial_conservation(min_samples=2)
```

Keep MD and crystal structures in separate WatCon networks: spatial conservation reads coordinates from every structure source, and a trajectory topology without coordinates raises an error.

### Thresholds

```python
# KIN conservation: fraction of structures that contain the interaction
conserved = kin.find_conserved_interactions(min_conservation=0.7)

# KIF: filter the returned importance dict
important = {k: v for k, v in kif.calculate_importance_scores().items() if v > 0.5}

# WatCon sites: fraction of structures with a water at the site
sites = watcon.find_conserved_water_sites(min_conservation=0.75, min_samples=3)

# PPN: significance and effect size
key = profile[(profile["p"] < 0.05) & (profile["excess"] > 0)].sort_values("excess", ascending=False)
```

### Performance

```python
# Fast trajectory (default). Leftover pairs → VDW. Slice the target to match stride.
kif.add_trajectory(..., target_values=rmsd[::10], fast=True, stride=10, n_jobs=-1)

# Detailed detectors (binary scores only; full interaction_types control)
kif.add_trajectory(..., target_values=rmsd[::10], fast=False, stride=10, n_jobs=-1)

# Nucleic-acid trajectories already fall back to detailed analysis.
```

For waters, `active_region=` or a smaller `water_shell_radius` cuts the cost most. For PPN, save the motion-correlation matrix and the contacts so later runs skip the trajectory.

### Interpreting protein vs water results

- High KIN conservation + high KIF importance: core contact that also tracks the CV.
- High conservation + low importance: structural scaffold.
- Low conservation + high importance: condition-specific / state-specific contact.
- PPN bottlenecks with high `excess` that are also conserved or KIF-important: strong candidates for allosteric relay residues.
- Treat WatCon scores separately; do not mix water edges into KIN/KIF conservation.

### Quality control

```python
print(f"KIN interactions: {len(kin.interactions)}")
print(f"Structures: {list(kin.structures)}")

for struct_id, result in kin.contact_results.items():
    print(f"{struct_id}: {len(result.interactions)} interactions")

conserved = kin.find_conserved_interactions(min_conservation=0.5)
print(f"Mean conservation: {np.mean([i.occupancy for i in conserved]):.2f}")

print(f"KIF frames: {kif.get_n_frames()}")
print(f"WatCon water counts: {watcon.get_water_interaction_counts()}")
```

`kin.interactions` is the de-duplicated union of all structures (each a single PDB with occupancy 1), so use the occupancies from `find_conserved_interactions` for conservation.

---

## Example: Complete Workflow

```python
import numpy as np
from MDAnalysis import Universe
from kinship import KINNetwork, KIFNetwork, WatConNetwork, ProteinPathNetwork
from kinship.analysis.collective_variables import extract_rmsd

# 1. Protein conservation (no waters)
kin = KINNetwork("PTP_Analysis")
for struct_id in ["Form_A", "Form_B", "Form_C"]:
    kin.add_structure(struct_id, topology=f"structures/{struct_id}.pdb")

conserved_protein = kin.find_conserved_interactions(min_conservation=0.6)
print(f"Step 1: {len(conserved_protein)} conserved protein interactions")

# 2. Protein importance vs RMSD (no waters)
rmsd_values = extract_rmsd(Universe("traj/ptp.prmtop", "traj/ptp.dcd"))

kif = KIFNetwork("PTP_Dynamics")
kif.add_trajectory("traj/ptp.prmtop", "traj/ptp.dcd", rmsd_values)
kif.calculate_importance_scores(method="correlation")
print("Step 2: top protein interactions")
print(kif.importance_table(n=5))

# 3. Water networks only on WatCon
watcon = WatConNetwork("PTP_Waters")
watcon.add_structure("Form_A", topology="structures/Form_A.pdb")
watcon.add_structure("Form_B", topology="structures/Form_B.pdb")
spatial = watcon.analyze_spatial_conservation(min_conservation=0.5, min_samples=2)
print(f"Step 3: {len(spatial.conserved_edges)} conserved water edges")

water_rmsd = extract_rmsd(Universe("traj/ptp_water.prmtop", "traj/ptp_water.dcd"))
wat_dyn = WatConNetwork("PTP_WaterDynamics")
wat_dyn.add_trajectory(
    "traj/ptp_water.prmtop",
    "traj/ptp_water.dcd",
    water_rmsd,
    water_mode="individual",
)
water_importance = wat_dyn.calculate_water_importance_scores()   # mutual information
print(f"Step 3b: {len(water_importance)} water-interaction importance scores")

# 4. Communication into the active site
ppn = ProteinPathNetwork.from_structure(
    "traj/ptp.prmtop", trajectory="traj/ptp.dcd", min_occupancy=0.25
)
ppn.add_motion_correlation()
site = [("A", 181), ("A", 215), ("A", 221)]
profile = ppn.communication_profile(site, n_null=100, seed=0)
print("Step 4: bottlenecks")
print(profile[profile["role"].isin(["bottleneck", "hub_bottleneck"])].head(10))

# 5. Visualize and save
kin.visualize("results/kin_conserved.pml", min_conservation=0.6)
kif.visualize("results/kif_important.pml", top_n=20)
wat_dyn.visualize("results/watcon_important_waters.pml", top_n=20)
ppn.visualize("results/site", sinks=site, profile=profile, top_n=10)

for struct_id, result in kin.results.items():
    result.save(f"results/kin_{struct_id}.h5")
kif.importance_to_csv("results/kif_importance.csv")
wat_dyn.importance_to_csv("results/water_importance.csv")
profile.to_csv("results/communication.csv", index=False)
```

---

## Troubleshooting

**No interactions found**  
Check the topology format and residue numbering (`first_res` / `last_res`). A structure without hydrogens raises a `ValueError`; add hydrogens first.

**Mostly VDW contacts on a trajectory**  
The fast path types salt bridges, hydrogen bonds, hydrophobic, aromatic, metal, and halogen contacts, and labels the rest `vdw`. Drop VDW with `interaction_types` and `fast=False`, or filter after detection.

**"Fast trajectory analysis requires a universe with charge information"**  
Use a topology with charges (prmtop, tpr, psf, pqr, mol2), or pass `fast=False`.

**A ligand is missing from the contacts**  
Ligands are analyzed only when named: `ligands=["LIG"]`. The "Left out of contact analysis" warning lists every residue that was skipped. Name metal ions too (`ligands=["GTP", "MG"]`) to detect metal coordination.

**Contacts are missing or look wrong on some frames of a trajectory**  
Check that molecules are whole on every frame. KINSHIP measures distances without periodic images and does not detect split molecules. Fix the trajectory first (`gmx trjconv -pbc mol -center`, cpptraj `autoimage`, or MDAnalysis `transformations.unwrap`).

**"share a number with a protein or nucleic-acid residue"** or **"share a number with each other"**  
The fast trajectory path identifies residues by number, so a named ligand cannot share one with the macromolecule or with another named ligand (one ATP 401 in each chain). Renumber the ligands or use `fast=False`.

**Ligand dashes in PyMOL go nowhere**  
Ligands are selected with their chain. If KINSHIP assigned chains, load the prepped file it wrote, not the original.

**`ca_only` raises `TypeError`**  
It was removed. Candidate pairs always use CA or backbone O for protein and C4'/P for nucleic acid; include ligands with `ligands=`.

**`ContactAnalyzer` rejects `distance_cutoff`**  
The constructor takes `scoring`, `interaction_types`, `min_sequence_separation`, `max_ca_distance`, and scorer options (`cutoff`, `midpoint`, `steepness`). Detector cutoffs are not options.

**`add_trajectory` overwrote my previous run**  
KIF stores one `"trajectory"` result. Use another `KIFNetwork` or `KIFNetwork.from_result`.

**Target length mismatch**  
`target_values` must match the number of analyzed frames. The `extract_*` functions return every frame, so slice with `[::stride]`. WatCon raises right after the analysis; KIF, `RegressionAnalyzer`, and `ClassificationAnalyzer` raise when scores are calculated.

**Classification error**  
Categorical importance needs exactly two class labels. For more states, compare them in pairs.

**My KIF top list doesn't match the method I meant**  
`get_top_interactions`, `calculate_residue_importance`, `importance_table`, and `visualize` use the most recent `calculate_importance_scores` call. Call the method you want last.

**No conserved water sites (empty `spatial.sites`)**  
`min_samples` defaults to 10 pooled waters per site. With few structures, pass `min_samples=` at most the number of structures to `analyze_spatial_conservation` and `find_conserved_water_sites`.

**`find_conserved_water_interactions` is not a list of `Interaction`s**  
It returns spatial edge keys from `analyze_spatial_conservation`. Use `spatial.edges_dataframe()` or `find_conserved_water_sites()`.

**"Stopping: N waters would be included"**  
More than `MAX_WATER_MOLECULES` (8200) waters in one frame. Use `active_region=`, a smaller `water_shell_radius`, or raise the constant in `kinship/core/constants.py`.

**Memory / long trajectories**  
Increase `stride`, keep `fast=True` with `n_jobs` (files on disk), and for waters use `active_region=` or a smaller `water_shell_radius`.

**PyMOL script looks empty**  
Load the PDB first (the `_prepped.pdb` if KINSHIP assigned chain IDs). Residue numbers and chain IDs must match the analyzed structure. PPN path groups load hidden: `enable path_0001` or `enable pair_01_*`.

**PPN `visualize` raises `TypeError`**  
An option the mode does not use was passed, e.g. `pairs=` with `sinks=`, `within` without `pairs`, or `n_null` with `profile=` (set those when computing the profile).

**PPN sink or pair end matches several residues**  
A bare residue number matches every chain. Use `("A", 99)` or a node id such as `"ASP-99-A"`.

**PPN p-values are all about 0.0099**  
That is the floor `1 / (n_null + 1)` for `n_null=100`. Rank by `excess`, or raise `n_null`.

**`MUSCLE not found`**  
Aligning more than two structures, or with `aligner="muscle"`, needs MUSCLE. Install it with `conda install bioconda::muscle` in the environment you run Python from (KINSHIP also looks next to the running Python), or pass `muscle_exe="/path/to/muscle"`. Two structures need no MUSCLE with the default `aligner="auto"`, and loading a FASTA with `MSAAligner().load(...)` never does.

**Subtraction lists contacts that look identical in both structures**  
Check `b_distance`. A value just past the cutoff is a borderline contact; use `tolerance=`. A short polar distance with `type == "vdw"` usually means the other structure has a hydrogen bond there, and the two structures were protonated differently.

**Low conservation**  
Identity conservation requires matching residue numbers/names. Homologs need an aligned `KINNetwork`: `kin.align()` by sequence, or `kin.align(aligner="structure")` when the sequences are too divergent. WatCon spatial conservation superposes structures onto the first automatically.

---

## References

- Getting started: `docs/getting-started/preparing-inputs.md`, `docs/getting-started/troubleshooting.md`
- Concepts: `docs/concepts/interaction-types.md`, `docs/concepts/conservation.md`
- User guides: `docs/user-guide/contacts.md`, `trajectory.md`, `kin.md`, `kif.md`, `watcon.md`, `protein-path.md`, `ligands.md`, `network-operations.md`, `visualization.md`, `saving-loading.md`
- PPN score derivations: `docs/development/protein-path-scores.md`
- Architecture: `docs/development/architecture.md`
- Code: `kinship/core/`, `kinship/contacts/`, `kinship/chemistry/`, `kinship/water/`, `kinship/kin/`, `kinship/kif/`, `kinship/watcon/`, `kinship/protein_path/`, `kinship/ligand/`
