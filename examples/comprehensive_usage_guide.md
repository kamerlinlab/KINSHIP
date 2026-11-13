# KINSHIP Comprehensive Usage Guide

This guide matches the current KINSHIP API. Contact detection produces a `ContactResult`. Network classes are facades over that result:

| Class | Default contacts | Purpose |
|-------|------------------|------------------|
| `ContactAnalyzer` | Configurable | Basic interaction analysis, no added frills |
| `KINNetwork` | Protein, binary, no waters | Determine conserved interactions across structures |
| `KIFNetwork` | Protein, sigmoid, no waters | Determine interactions important to a particular structure change. |
| `WatConNetwork` | Waters included | Describe the water networks, includes KIN and KIF-style scoring. |

Every class analyzes protein and nucleic acid. A ligand is included only when it is named with `ligands=` (see [Ligands](#ligands)).

Water analysis belongs on `WatConNetwork`. `KINNetwork` and `KIFNetwork` default to `include_waters=False`. Passing `include_waters=True` to `add_structure` or `add_trajectory` overrides that, but their conservation and importance methods are built for protein contacts.

## Table of Contents

1. [Setup](#setup)
2. [ContactAnalyzer](#contactanalyzer)
3. [KIN Network: Structure Comparison](#kin-network-structure-comparison)
4. [KIF Network: Trajectory Analysis](#kif-network-trajectory-analysis)
5. [WatCon Network: Water-Mediated Interactions](#watcon-network-water-mediated-interactions)
6. [Combined Analyses](#combined-analyses)
7. [PyMOL Visualization](#pymol-visualization)
8. [Advanced Features](#advanced-features)
9. [Tips and Best Practices](#tips-and-best-practices)
10. [Complete Workflow](#example-complete-workflow)
11. [Troubleshooting](#troubleshooting)

---

## Setup

```python
from kinship import (
    ContactAnalyzer,
    InteractionType,
    KINNetwork,
    KIFNetwork,
    WatConNetwork,
)
from kinship.analysis.collective_variables import extract_rmsd, extract_distance
import numpy as np
import pandas as pd


def residue_id(interaction, first=True):
    """NAME-NUM-CHAIN token from an Interaction endpoint."""
    endpoint = interaction.endpoint1 if first else interaction.endpoint2
    return endpoint.node_id()
```

`Interaction` objects use `endpoint1` / `endpoint2`, not `res1_name` fields. Use `endpoint.node_id()`, `endpoint.is_water`, and `interaction.interaction_type`.

---

## ContactAnalyzer

`ContactAnalyzer` is the detection engine. Networks wrap it; you can also use it alone and convert the result.

Constructor arguments are `scoring`, `interaction_types`, `min_sequence_separation`, and `max_ca_distance`. Sigmoid `cutoff` is a scorer argument (`ContactAnalyzer(scoring="sigmoid", cutoff=6.0)`). Detector cutoffs are not passed as `distance_cutoff` / `hbond_angle_cutoff`.

```python
from kinship import ContactAnalyzer, InteractionType

# Binary occupancy (KIN-style) or sigmoid scores (KIF-style)
analyzer = ContactAnalyzer(scoring="binary")

result = analyzer.analyze("protein.pdb")
print(result.n_interactions)
print(result.to_dataframe().head())

hbonds = result.filter_by_type([InteractionType.HBOND])

# Trajectory: fast vectorized path by default
traj = analyzer.analyze("top.pdb", "traj.xtc", stride=10, fast=True, n_jobs=-1)
```

Exclude van der Waals (noisy; often a fallback for leftover close pairs):

```python
no_vdw = [t for t in InteractionType if t != InteractionType.VDW]
analyzer = ContactAnalyzer(scoring="sigmoid", interaction_types=no_vdw)

# interaction_types is honored by the detailed detectors.
# The fast trajectory path still labels leftover close pairs as VDW.
result = analyzer.analyze("top.pdb", "traj.xtc", fast=False)
```

Fix periodic boundaries before analysis: every molecule must be whole on every analyzed frame (`gmx trjconv -pbc mol -center`, cpptraj `autoimage`, or MDAnalysis `transformations.unwrap`). Distances ignore periodic images and split molecules are not detected, so a broken trajectory gives wrong or missing contacts without an error.

### Ligands

Name each ligand to include it. Anything that is not protein, nucleic acid, water, or a named ligand (ions, cofactors, additives) is left out, with a warning that lists it.

```python
result = analyzer.analyze("complex.pdb", ligands=["ATP"])                  # residue names
result = analyzer.analyze("complex.pdb", ligands="resname ATP and resid 401")  # one copy
result = analyzer.analyze("complex.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})  # one label for KIN

protein_only = result.without_ligands()   # same contacts, ligand contacts dropped
```

A bare string is a selection, so name one residue as a list. The networks accept `ligands=` in `add_structure`, `add_trajectory`, and `from_structures`, and have `without_ligands()` too.

Ligand atom roles (donors, acceptors, charged groups, rings, hydrophobic carbons and halogens) are read from the ligand's bonds and hydrogens, so every detector types ligand contacts on both the detailed and fast paths. Ligand endpoints have kind `ligand` and part `whole`. Metal coordination is not detected: a named metal ion has only vdW contacts, and a warning says so.

`ProteinPathNetwork.from_structure(..., ligands=["GTP"])` adds each named ligand as a node that paths can pass through and that can be a sink (`sinks=["GTP"]`). Only protein residues are ranked; ligands have no rows in `rank_nodes()` or `communication_profile()` and no spheres in PyMOL.

PyMOL scripts select ligands by number, name, and chain, so copies in different chains are drawn apart. When KINSHIP assigned missing chains, load the `_prepped.pdb` or `_prepped.pqr` file named in `result.metadata["prepped_pdb"]`.

AP-Net SAPT0 energies are separate and run only when you call `LigandInteractionAnalyzer`. Merge its contacts into a geometric result; they replace the geometric ligand–protein contacts:

```python
from kinship.ligand import LigandInteractionAnalyzer

energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="ATP")
merged = result.merge(energies.to_contact_result())
merged.get_score_channel("sapt_energy")   # kcal/mol; NaN for non-AP-Net contacts
```

See `docs/user-guide/ligand-integration.md` for the details.

Attach an existing result to a network without re-detecting:

```python
kin = KINNetwork.from_result(result, name="from_contacts")
kif = KIFNetwork.from_result(result, target_values=rmsd, name="from_contacts")
wat = WatConNetwork.from_result(result, name="from_contacts")  # only if the result includes waters
```

---

## KIN Network: Structure Comparison

`KINNetwork` compares **protein** contacts across structures (crystal forms, mutants, homologs). Without alignment, conservation is identity-based: the same endpoints (residue name, number, chain, main chain or side chain) and interaction type must appear in enough structures. After `align()` (or `KINNetwork.from_structures(...)`), contacts are matched by the MSA columns of their two residues, whatever the interaction type.

Waters are left out by default (`include_waters=False`). Aligned shared contacts never include them. A named ligand is not in the alignment: it is matched by its label (or residue name), so `msa_pos` is `("ligand", label)` on that side and the contact is conserved whatever the ligand's residue number.

Two structures are aligned with a pairwise BLOSUM62 alignment whose end gaps are free, so a shorter protein aligned to a longer homolog leaves the extra residues as one overhang. Three or more are aligned with MUSCLE. `aligner="muscle"` uses MUSCLE for two structures too. MUSCLE is looked up as `muscle_exe=` as given, then `PATH`, then the running Python's folder (a conda environment's `bin`, even when not activated); when it is needed and missing, aligning raises an error. `kin.metadata["alignment_method"]` says which ran. Loading a FASTA alignment with `MSAAligner().load(...)` still needs MUSCLE, because `MSAAligner()` checks for it when it is created. Identity-based comparison (no `align()`) does not need MUSCLE. Sequences are read with MDAnalysis, so prmtop, psf, and tpr topologies work.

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
```

Optional conservation strategies (sequence/structural mapping must already be available on the results if you use those engines):

```python
identity = kin.analyze_conservation("identity")
# sequence / structural / spatial require mapped positions or coordinates
```

For homologs with different numbering, align the network so contacts are matched by MSA column. `KINNetwork.from_structures([...], chain="A")` analyzes and aligns in one step.

```python
kin.align(chain="A")  # two structures: pairwise; aligner="muscle" for MUSCLE
# or reuse an alignment (MUSCLE must still be installed):
# from kinship.alignment.msa import MSAAligner
# kin.align(chain="A", msa=MSAAligner().load("family.fasta"))

shared = kin.shared_contacts(min_structures=2)   # SharedContact list, MSA space
conserved_ptp1b = kin.find_conserved_interactions(0.8, structure="PTP1B")  # PTP1B numbering
print(kin.summary(min_structures=2))
kin.visualize("ptp1b_conserved.pml", structure="PTP1B", mode="conserved", min_conservation=0.8)
```

### Example 3: Statistics and export

```python
stats = kin.analyze()
print(stats["n_interactions"], stats["num_conserved"])

# Per-structure contact tables
for struct_id, result in kin.results.items():
    result.to_dataframe().to_csv(f"kin_{struct_id}.csv", index=False)
    # columns: contact_id, res1_name, res1_num, res2_name, res2_num, interaction_type,
    #          res1_part, res2_part, distance, occupancy

# Aligned networks only: shared contacts, one row per MSA column pair
df = kin.to_dataframe(min_structures=2)
# columns: msa_pos1, msa_pos2, n_structures, conservation_score, dominant_type, structures
df.to_csv("kin_shared.csv", index=False)

# Aligned networks only: every contact side by side across structures
table = kin.compare()
# columns: present_in, ligand, msa_pos1, msa_pos2, then per structure <id>, <id>_type,
#          <id>_occupancy, and type_changed
```

`kin.align(selections={...})` aligns chosen residues in place of `chain`, in the order given; see the README. `kin.subtract(a, b)` works on MD topologies too: it reads coordinates from the prepped PDB/PQR written next to a topology without coordinates, and superposes structures on CA atoms matched by MSA column.

KIN does not compute JS distance or mutual information. Those live on `KIFNetwork` (two conformational classes) or `ClassificationAnalyzer` / `RegressionAnalyzer` given `ContactResult` objects.

---

## KIF Network: Trajectory Analysis

`KIFNetwork` scores **protein** contacts along a trajectory and ranks them against a target (RMSD, distance, open/closed labels). Defaults: sigmoid scoring, `include_waters=False`, `fast=True`.

`add_trajectory` stores a single result under the source id `"trajectory"`. A second call **replaces** the first. Use separate `KIFNetwork` instances (or `KIFNetwork.from_result`) to compare trajectories.

### Example 1: Continuous target (RMSD)

```python
from MDAnalysis import Universe

universe = Universe("traj/ptp_md.prmtop", "traj/ptp_md.dcd")
rmsd = extract_rmsd(universe)

kif = KIFNetwork("PTP_MD")
kif.add_trajectory(
    topology="traj/ptp_md.prmtop",
    trajectory="traj/ptp_md.dcd",
    target_values=rmsd,
    target_type="continuous",
    stride=10,
)

# auto → correlation for continuous targets
importance = kif.calculate_importance_scores(method="correlation")
for key, score in kif.get_top_interactions(n=10):
    print(f"  {key}: {score:.4f}")

mi = kif.calculate_importance_scores(method="mutual_info")
print(kif.calculate_residue_importance())
```

Drop VDW and use detailed detectors (the fast path still emits VDW even if you omit it from config):

```python
kif = KIFNetwork(
    "PTP_MD",
    contact_analyzer_config={
        "interaction_types": [t for t in InteractionType if t != InteractionType.VDW],
    },
)
kif.add_trajectory(
    "traj/ptp_md.prmtop",
    "traj/ptp_md.dcd",
    rmsd,
    target_type="continuous",
    fast=False,
)
```

### Example 2: Compare two trajectories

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

### Example 3: Two conformational states

Classification importance requires **exactly two** classes. `method="auto"` / `"chisquare"` uses Jensen–Shannon distance.

```python
# 0 = closed, 1 = open; length must match analyzed frames (after stride)
state_labels = np.loadtxt("analysis/states.txt")

kif = KIFNetwork("PTP_States")
kif.add_trajectory(
    "traj/ptp_states.prmtop",
    "traj/ptp_states.dcd",
    state_labels,
    target_type="categorical",
)

js = kif.calculate_importance_scores(method="chisquare")
mi = kif.calculate_importance_scores(method="mutual_info")

print("State-discriminating interactions:")
for key, score in kif.get_top_interactions(n=15):
    print(f"  {key}: {score:.4f}")
```

---

## WatCon Network: Water-Mediated Interactions

Use `WatConNetwork` for water–water and water–macromolecule contacts. It sets `include_waters=True`.

`water_mode`:

- `"individual"` — keep water residue IDs (default for static structures).
- `"clustered"` — map waters onto density sites (`WCL`) on a **trajectory**.

### Ligands and the active-region sphere

`active_region` and `tag_selection` are different jobs.

`active_region` limits which waters are analyzed. Pass an MDAnalysis selection, usually the ligand (`"resname ATP"` or `"resname atp"`). With `active_region_only=True` (the default), only waters within `active_region_radius` (default 8 Å) of it are analyzed, in place of the water shell. Protein, nucleic-acid, and named-ligand contacts with each other are not limited: they cover the whole system. Name the ligand in `ligands=` as well; otherwise it only sets the sphere, its own contacts are left out, and a warning says so.

`WatConNetwork.add_structure` and `add_trajectory` keep every contact by default. Pass `water_contacts_only=True` to keep only contacts that involve a water or water site. In the PyMOL scripts, water contacts are in their own `Water_Interactions` group, so they can be toggled separately from `Solute_Interactions`.

`active_region_com=True` centers that sphere on the reference center of mass from frame 0, fixed for the whole run. Leave it false to follow the reference atoms with `sphzone`.

Without an active region, `water_shell_radius` (default 8.0 Å) keeps waters within that distance of any protein, nucleic-acid, or named-ligand atom, re-evaluated on every frame. Pass `None` for every water.

`tag_selection` does not change what is calculated. After contacts exist, it tags ones whose macromolecule residue falls in that selection so `summarize_water_network("active_region")` can filter them.

In clustered mode the ligand is solute, not water. Water–ligand and water–water pairs are scored with the same sigmoid as protein contacts, then moved onto the `WCL` sites those waters were assigned to. A water–water pair becomes one `WCL`–`WCL` contact when the two waters sit at different sites. Protein–ligand and protein–protein contacts are kept as in individual mode (unless `water_contacts_only=True`). Contact score is occupancy (fraction of frames). `calculate_water_importance_scores` ranks those same contact columns against a target when you have one.

There is no maximum site count. Fewer peaks survive a higher `site_density_threshold` (default 1.0, bulk water on the DX scale). `site_grid_spacing` (default 0.5 Å) sets the grid spacing. Both are arguments of `analyze` and `add_trajectory`.

The fast path refuses more than `MAX_WATER_MOLECULES` (8200) waters in one frame. Raise that in `kinship/core/constants.py`. The same file holds `MIN_MEAN_CONTACT_SCORE` (0.1), the mean score below which a contact is dropped.

```python
watcon.add_trajectory(
    topology="system.prmtop",
    trajectory="traj.dcd",
    target_values=np.zeros(n_frames),
    water_mode="clustered",
    active_region="resname ATP",
    active_region_radius=8.0,
    site_density_threshold=1.0,
    site_grid_spacing=0.5,
)
```

Static conservation does not cluster per PDB. After all structures are added, `analyze()` / `analyze_spatial_conservation()` runs **HDBSCAN on all water coordinates together**. Trajectory site finding stays on the density grid (`add_trajectory(..., water_mode="clustered")`).

`analyze_spatial_conservation()` superposes later PDBs onto the first added structure (protein CA). Pass `transforms=` to override.

Crystal `WaterSite.occupancy` is the **fraction of PDBs** in that HDBSCAN site. Trajectory density occupancy is the **fraction of frames** with a water at that grid maximum. `analyze_spatial_conservation()` skips the `"trajectory"` source; do not use it to rank MD sites.

### Example 1: Rank conserved crystal waters (HDBSCAN)

`add_structure` stores oxygens. Clustering happens in `analyze_spatial_conservation()`.

```python
from kinship.watcon import WatConNetwork
from kinship.water.coordinates import export_sites_to_pdb

watcon = WatConNetwork("xtal_waters")
watcon.add_structure("form_a", topology="form_a.pdb")
watcon.add_structure("form_b", topology="form_b.pdb")
watcon.add_structure("form_c", topology="form_c.pdb")

spatial = watcon.analyze_spatial_conservation(min_conservation=0.5)

ranked = sorted(
    spatial.sites.values(),
    key=lambda site: site.occupancy,
    reverse=True,
)
for site in ranked:
    print(site.site_id, site.occupancy, site.center)

conserved = watcon.find_conserved_water_sites(min_conservation=0.5)
export_sites_to_pdb(ranked, "conserved_sites.pdb")  # B-factor = occupancy
print(spatial.sites_dataframe().sort_values("occupancy", ascending=False))
```

`watcon.shared_sites` is the same dict as `spatial.sites`.

### Example 2: Rank trajectory density sites by frame occupancy

`water_mode="clustered"` builds density-grid sites (`WCL`). Site occupancy (fraction of frames a water sits at that maximum) comes from `compute_density_sites`. `add_trajectory` also stores clustered **contacts**; those occupancies are “fraction of frames the contact is on,” which is not the same number.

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

ranked = sorted(
    result.sites.values(),
    key=lambda site: site.occupancy,
    reverse=True,
)
for site in ranked:
    print(site.site_id, site.occupancy, site.center)

export_sites_to_pdb(ranked, "traj_sites.pdb")
```

**Network plus clustered contacts** (`add_trajectory` still requires `target_values` matching the analyzed frame count)

```python
import numpy as np
from kinship.watcon import WatConNetwork

n_frames = 500
watcon = WatConNetwork("md_waters")
watcon.add_trajectory(
    topology="system.prmtop",
    trajectory="traj.dcd",
    target_values=np.zeros(n_frames),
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
    min_conservation=0.5,
    local_density_radius=6.0,
)
print(spatial.sites_dataframe().head())
print(spatial.edges_dataframe().head())
print(spatial.commonality_dataframe())

conserved_sites = watcon.find_conserved_water_sites(min_conservation=0.5)
conserved_edges = watcon.find_conserved_water_interactions(min_conservation=0.5)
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

### Example 4: Water importance along a trajectory

`calculate_water_importance_scores` ranks **water interaction** columns against a continuous target. Call `add_trajectory` first. Frame count after analysis (including `stride`) must match `target_values`.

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

stats = watcon.analyze()
print(stats["water_interaction_counts"])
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

## Combined Analyses

Keep protein conservation/importance on KIN/KIF and hydration on WatCon. Compare residue sets after the fact.

### Example 1: Protein conservation plus water conservation

```python
kin = KINNetwork("PTP_Structures")
kin.add_structure("Form_A", topology="ptp_a.pdb")
kin.add_structure("Form_B", topology="ptp_b.pdb")
protein_conserved = kin.find_conserved_interactions(min_conservation=0.5)

watcon = WatConNetwork("PTP_Waters")
watcon.add_structure("Form_A", topology="ptp_a.pdb")
watcon.add_structure("Form_B", topology="ptp_b.pdb")
spatial = watcon.analyze_spatial_conservation(min_conservation=0.5)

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

KIF importance is keyed by `interaction.key.to_token()`.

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
    score = trajectory_important.get(token, 0.0)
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
result = analyzer.analyze("traj/ptp_md.prmtop", "traj/ptp_md.dcd", include_waters=False)

rmsd = extract_rmsd(universe)
rg = extract_radius_of_gyration(universe)
dist = extract_distance(
    universe,
    "resid 10 and name CA",
    "resid 50 and name CA",
)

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

---

## PyMOL Visualization

Load the structure in PyMOL, then run the script. Each `visualize` call writes into a `visualization` directory next to the path you pass. The score is in the filename and the first line of the script, so KIF importance, KIN conservation, WatCon occupancy, and WatCon importance do not overwrite each other. For `kin.visualize("results/kin_conserved.pml")` the dashes are `results/visualization/kin_conserved_kin_conservation_interactions.pml`. Colors follow interaction type; dash radius follows that score. Protein anchors use CA, waters use O, nucleic acids use C4'.

### Conserved protein interactions (KIN)

```python
kin = KINNetwork("PTP")
kin.add_structure("Form_A", topology="ptp_a.pdb")
kin.add_structure("Form_B", topology="ptp_b.pdb")

kin.visualize(
    "ptp_conserved.pml",
    min_conservation=0.5,
)
```

KIN PyMOL export uses conserved interactions and occupancy as the score. It does not take `color_by_type` as a KIN-specific flag; type coloring is the exporter default.

### Trajectory importance (KIF)

```python
kif.visualize("ptp_importance.pml", top_n=20)
```

KIF draws the top-N important interactions. Unsupported kwargs such as `color_by_importance` are ignored.

### Water network (WatCon)

```python
watcon.visualize("ptp_waters.pml", min_score=0.0, color_by_type=True)
```

If you already computed `calculate_water_importance_scores()`, those scores are used for dash radius. WatCon visualization is PyMOL-only.

---

## Advanced Features

### Custom interaction types

```python
from kinship import InteractionType

types = [
    InteractionType.HBOND,
    InteractionType.SALT_BRIDGE,
    InteractionType.HYDROPHOBIC,
    InteractionType.PI_PI,
    InteractionType.CATION_PI,
]
kin = KINNetwork("no_vdw", contact_analyzer_config={"interaction_types": types})
kif = KIFNetwork("no_vdw", contact_analyzer_config={"interaction_types": types})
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

u = Universe("top.pdb", "traj.xtc")
rmsd = extract_rmsd(u, selection="protein and name CA")
```

Target arrays must have one value per **analyzed** frame (`stride` included).

### Network differences

`subtract_networks`, `add_networks`, `intersect_networks`, and `symmetric_difference` accept a `ContactResult`, a `KINNetwork`, a `KIFNetwork`, a `WatConNetwork`, or a list of those. The same contact is the same endpoint identity and interaction type, so a water and a protein residue that share a residue number stay distinct. `match_type=False` ignores the interaction type.

```python
from kinship.visualization import subtract_networks

only_in_kin = subtract_networks(kin, watcon, name_a="KIN", name_b="WatCon")
print(only_in_kin.summary())
only_in_kin.visualize("only_in_kin.pml")
```

A list of `(res1, res2, type)` tuples still matches on residue number only.

A water cluster and an individual water are the same contact when their coordinates are within `site_cutoff` (default 1.5 Å). The protein partner still matches by residue identity. If both networks have structure files, the second is superimposed on the first before that distance is measured.

Homologs in an aligned `KINNetwork` use MSA columns instead. Both structures have to be in the same aligned network:

```python
from kinship.kin import KINNetwork

kin = KINNetwork.from_structures(["prot1.pdb", "prot2.pdb"], chain="A")
only_in_prot1 = kin.subtract("prot1", "prot2")
only_in_prot1.visualize("only_in_prot1.pml")
```

`msa_pos1` and `msa_pos2` are the alignment columns. `res1` and `res2` are residue numbers in `prot1`, which is the structure to load with `only_in_prot1.pml`. A water partner is compared by coordinate after superposition, not by its residue number, so a cluster and an individual water at the same place cancel.

Contacts are detected with hard cutoffs, so a contact can be "missing" from `prot2` only because the same residues sit a few hundredths of an Å past the cutoff there. Each subtracted protein contact also reports `b_distance`, the closest distance between the residues on the same MSA columns in `prot2`, measured over the atoms the detector uses. `b_structure` names the structure it came from. Both are `None` without a structure file or at an alignment gap. `tolerance=` (Å) drops van der Waals and hydrophobic contacts whose `b_distance` is within the detector cutoff plus `tolerance`. Hydrogen bonds, salt bridges, and aromatic contacts also depend on angles or chemistry and are never dropped:

```python
df = kin.subtract("prot1", "prot2").to_dataframe()
print(df[["res1", "res2", "type", "distance", "b_distance"]].sort_values("b_distance"))

only_in_prot1 = kin.subtract("prot1", "prot2", tolerance=0.5)
```

**Protonate every structure the same way.** A hydrogen bond needs a donor–hydrogen–acceptor angle within 45° of linear, so it depends on where the hydrogens were placed. Structures protonated with different tools (for example AMBER `tleap` and `reduce`) can differ by 20–30° at the same heavy-atom geometry. The same contact is then a hydrogen bond in one structure and a van der Waals contact in the other, and `subtract` reports it as a difference.

### Custom residue names

To add a nonstandard amino acid, edit one file: `kinship/chemistry/custom_residues.py`. Add one `CustomResidue(...)` per residue name to `CUSTOM_RESIDUES`. Its docstring lists every field and gives examples. Nothing else needs to be edited. Two cases need no edits at all: a water name (pass `water_names` to `analyze()` with `include_waters=True`), and a ligand (name it in `ligands=`; its atom roles are read from the structure). Protonation-state names from AMBER, CHARMM, and GROMACS (`HID`/`HIE`/`HIP`, `HSD`/`HSE`/`HSP`, `LYSH`, `LYSN`, `CYSH`, `CYS2`, `ASPH`, `GLUH`, `HISA`/`HISB`/`HISD`/`HISE`/`HISH`, and others), phosphoresidues (`SEP`, `TPO`, `PTR`, `CSP`), and `MSE` are already registered.

```python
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

### Choosing a network class

| Scenario | KIN | KIF | WatCon |
|----------|-----|-----|--------|
| Compare static protein structures | ✓ | | |
| Protein contacts vs RMSD / distance | | ✓ | |
| Two conformational states | | ✓ | |
| Water sites, hydration graphs, water CVs | | | ✓ |
| MSA-mapped homolog contacts | ✓ (`align()` / `from_structures`) | | |

### Water mode (WatCon only)

```python
# Individual residue IDs: one structure or one trajectory
watcon.add_structure("md", topology="system.pdb", trajectory="traj.dcd", water_mode="individual")

# Static conservation: add PDBs, then HDBSCAN all waters together
watcon.add_structure("xtal_a", topology="form_a.pdb")
watcon.add_structure("xtal_b", topology="form_b.pdb")
watcon.analyze_spatial_conservation()
```

### Thresholds

```python
# KIN conservation: fraction of structures that contain the interaction
conserved = kin.find_conserved_interactions(min_conservation=0.7)

# KIF: filter the returned importance dict
important = {k: v for k, v in kif.calculate_importance_scores().items() if v > 0.5}

# WatCon spatial conservation: fraction of structures represented at a site
spatial = watcon.analyze_spatial_conservation(min_conservation=0.75)
```

### Performance

```python
# Fast protein trajectory (default). Fewer chemistry types; leftover pairs → VDW.
kif.add_trajectory(..., fast=True, stride=10, n_jobs=-1)

# Detailed detectors (nucleic acids, interaction_types including/excluding VDW)
kif.add_trajectory(..., fast=False, stride=10, n_jobs=-1)

# Nucleic-acid trajectories already fall back to detailed analysis.
```

### Interpreting protein vs water results

- High KIN conservation + high KIF importance: core contact that also tracks the CV.
- High conservation + low importance: structural scaffold.
- Low conservation + high importance: condition-specific / state-specific contact.
- Treat WatCon scores separately; do not mix water edges into KIN/KIF conservation.

### Quality control

```python
print(f"KIN interactions: {len(kin.interactions)}")
print(f"Structures: {list(kin.structures)}")
print(f"Average occupancy: {np.mean([i.occupancy for i in kin.interactions]):.2f}")

for struct_id, result in kin.contact_results.items():
    print(f"{struct_id}: {len(result.interactions)} interactions")

print(f"KIF frames: {kif.get_n_frames()}")
print(f"WatCon water counts: {watcon.get_water_interaction_counts()}")
```

---

## Example: Complete Workflow

```python
import numpy as np
from MDAnalysis import Universe
from kinship import KINNetwork, KIFNetwork, WatConNetwork
from kinship.analysis.collective_variables import extract_rmsd

# Protein conservation (no waters)
kin = KINNetwork("PTP_Analysis")
for struct_id in ["Form_A", "Form_B", "Form_C"]:
    kin.add_structure(struct_id, topology=f"structures/{struct_id}.pdb")

conserved_protein = kin.find_conserved_interactions(min_conservation=0.6)
print(f"Step 1: {len(conserved_protein)} conserved protein interactions")

# Protein importance vs RMSD (no waters)
universe = Universe("traj/ptp.prmtop", "traj/ptp.dcd")
rmsd_values = extract_rmsd(universe)

kif = KIFNetwork("PTP_Dynamics")
kif.add_trajectory("traj/ptp.prmtop", "traj/ptp.dcd", rmsd_values)
print("Step 2: top protein interactions")
for key, score in kif.get_top_interactions(n=5):
    print(f"  {key}: {score:.4f}")

# Water networks only on WatCon
watcon = WatConNetwork("PTP_Waters")
watcon.add_structure("Form_A", topology="structures/Form_A.pdb")
watcon.add_structure("Form_B", topology="structures/Form_B.pdb")
spatial = watcon.analyze_spatial_conservation(min_conservation=0.5)
print(f"Step 3: {len(spatial.conserved_edges)} conserved water edges")

wat_dyn = WatConNetwork("PTP_WaterDynamics")
wat_dyn.add_trajectory(
    "traj/ptp_water.prmtop",
    "traj/ptp_water.dcd",
    rmsd_values,
    water_mode="individual",
)
water_importance = wat_dyn.calculate_water_importance_scores()
print(f"Step 3b: {len(water_importance)} water-interaction importance scores")

kin.visualize("results/kin_conserved.pml", min_conservation=0.6)
kif.visualize("results/kif_important.pml", top_n=20)
watcon.visualize("results/watcon_waters.pml")
wat_dyn.visualize("results/watcon_important_waters.pml")

for struct_id, result in kin.results.items():
    result.to_dataframe().to_csv(f"results/kin_{struct_id}.csv", index=False)
kif.to_dataframe().to_csv("results/kif_results.csv", index=False)
```

---

## Troubleshooting

**No interactions found**  
Check topology format, residue numbering (`first_res` / `last_res`), and that `fast=False` is used if you need detailed chemistry. VDW-only results often mean leftover close pairs on the fast path.

**A ligand is missing from the contacts**  
Ligands are analyzed only when named: `ligands=["LIG"]`. The "Left out of contact analysis" warning lists every residue that was skipped.

**Contacts are missing or look wrong on some frames of a trajectory**  
Check that molecules are whole on every frame. KINSHIP measures distances without periodic images and does not detect split molecules. Fix the trajectory first (`gmx trjconv -pbc mol -center`, cpptraj `autoimage`, or MDAnalysis `transformations.unwrap`).

**"share a number with a protein or nucleic-acid residue"** or **"share a number with each other"**  
The fast trajectory path identifies residues by number, so a named ligand cannot share one with the macromolecule or with another named ligand (one ATP 401 in each chain). Renumber the ligands or use `fast=False`.

**Ligand dashes in PyMOL go nowhere**  
Ligands are selected with their chain. If KINSHIP assigned chains, load the prepped file it wrote, not the original.

**`ca_only` raises `TypeError`**  
It was removed. Candidate pairs always use CA/C4'/P for the macromolecule; include ligands with `ligands=`.

**`ContactAnalyzer` rejects `distance_cutoff`**  
Pass `scoring`, `interaction_types`, `min_sequence_separation`, and `max_ca_distance` only.

**`add_trajectory` overwrote my previous run**  
KIF stores one `"trajectory"` result. Use another `KIFNetwork` or `KIFNetwork.from_result`.

**Target length mismatch**  
`target_values` must match the number of analyzed frames (trajectory length and `stride`). WatCon raises if they differ.

**Classification error**  
KIF categorical importance needs exactly two class labels.

**`find_conserved_water_interactions` is not a list of `Interaction`s**  
It returns spatial edge keys from `analyze_spatial_conservation`. Use `spatial.edges_dataframe()` or `find_conserved_water_sites()`.

**Memory / long trajectories**  
Increase `stride`, keep `fast=True` for protein KIF, and use clustered water sites for multi-structure WatCon.

**PyMOL script looks empty**  
Load the PDB first. Residue numbers and chain IDs must match the analyzed structure.

**`MUSCLE not found`**  
Aligning more than two structures, aligning with `aligner="muscle"`, or loading a FASTA with `MSAAligner().load(...)`, needs MUSCLE. Install it with `conda install bioconda::muscle` in the environment you run Python from (KINSHIP also looks next to the running Python), or pass `muscle_exe="/path/to/muscle"`. Two structures need no MUSCLE with the default `aligner="auto"`.

**Subtraction lists contacts that look identical in both structures**  
Check `b_distance`. A value just past the cutoff is a borderline contact; use `tolerance=`. A short polar distance with `type == "vdw"` usually means the other structure has a hydrogen bond there, and the two structures were protonated differently.

**Low conservation**  
Identity conservation requires matching residue numbers/names. Homologs need an aligned `KINNetwork`: `kin.align()` by sequence, or `kin.align(aligner="structure")` when the sequences are too divergent. Align coordinates before WatCon spatial conservation.

---

## References

- Architecture: `docs/architecture.md`
- Contacts: `docs/user-guide/contacts.md`
- Conservation: `docs/user-guide/conservation.md`
- WatCon: `docs/user-guide/watcon.md`
- Code: `kinship/core/`, `kinship/contacts/`, `kinship/water/`, `kinship/kin/`, `kinship/kif/`, `kinship/watcon/`
