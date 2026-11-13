# KINSHIP - Unified Protein Interaction Network Analysis

KINSHIP is a unified Python package that combines [KIN (Key Interaction Networks)](https://github.com/kamerlinlab/KIN), [KIF (Key Interactions Finder)](https://github.com/kamerlinlab/KIF), and [WatCon](https://doi.org/10.1021/jacsau.5c00447) in one framework for protein and water interaction networks.

## Overview
KINSHIP provides a comprehensive system for analyzing non-covalent interaction networks in proteins with complementary approaches:
| Analysis | Description | Origin |
|---|---|---|
| **Contact analysis** | Detect non-covalent contacts in a structure or trajectory, with binary or continuous scores | Core |
| **Shared networks** | Compare contacts across homologous structures using a sequence alignment | KIN |
| **Regression** | Rank contacts by correlation or mutual information with a collective variable | KIF |
| **Classification** | Rank contacts that separate two conformational states | KIF |
| **Water networks** | Track individual waters or density sites, and find spatially conserved water sites across structures | WatCon | 
| **Graph theory-based classification** | Graph theory metrics, including shortest paths, degree, centrality measures | WatCon |
| **Protein path communication** | Find residues that relay shortest paths from distal residues to a functional site, with significance against random sites | Extended |
| **Ligand analysis** | Decompose protein–ligand contacts into SAPT0 energy components with AP-Net | Extended |
| **Network operations** | Union, intersection, and difference of contact networks, including alignment-aware subtraction | Extended |


## Key features

### Contact detection

A single structure uses the detailed detectors: salt bridges, hydrogen bonds, hydrophobic contacts, π–π stacking, cation–π, and van der Waals, plus base pairing and base stacking when nucleic acids are present. Van der Waals is the fallback when no more specific contact is found.

A trajectory defaults to the fast path (`fast=True`). That path scores salt bridges, hydrogen bonds, hydrophobic contacts, π–π stacking, cation–π, and a generic other contact. It needs a topology that carries charges, such as a prmtop, tpr, pqr, psf, parm7, or mol2 file. `fast=False` runs the detailed detectors on every sampled frame. `n_jobs` parallelizes frames for both paths when the topology and trajectory are files on disk.

Every analyzed structure must contain hydrogen atoms. Hydrogen bonds use the donor–hydrogen–acceptor angle, so a structure without hydrogens is rejected.

Fix periodic boundaries before analysis: every molecule must be whole on every analyzed frame. Distances are measured without periodic images, and KINSHIP does not check for split molecules, so a residue or chain split across the box gives wrong or missing contacts without an error. Use, for example, `gmx trjconv -pbc mol -center`, cpptraj `autoimage`, or MDAnalysis `transformations.unwrap`.

### Water contacts

`include_waters=True` adds water–solute and water–water hydrogen bonds. Waters within `water_shell_radius` (default 8 Å) of any protein, nucleic-acid, or named-ligand atom are kept, re-evaluated on every frame. `water_mode="individual"` keeps each water molecule. `water_mode="clustered"` groups waters into density sites and can write a density map and a hotspot PDB.

`water_names=` sets which residue names are water (default HOH, WAT, SOL, H2O, TIP3, TIP4, TIP5, SPC, OW). Custom names, such as `water_names=["T3P"]`, are used by every detector and by `WatConNetwork`; the water oxygen may be named O, O1, or OW. Pass the same list to `LigandInteractionAnalyzer(water_names=...)`. To change the defaults for every analysis, edit `DEFAULT_WATER_NAMES` in `kinship/core/endpoints.py`.

### Ligands

Protein and nucleic acid are always analyzed. A ligand is analyzed only when it is named with `ligands=`, so a structure with several ligands, cofactors, or crystallization additives never includes one by accident. Ions and any other residue that is not named are left out, and a warning lists them.

```python
result = analyzer.analyze("complex.pdb", ligands=["ATP"])            # residue names
result = analyzer.analyze("complex.pdb", ligands="resname ATP and resid 401")  # a selection
result = analyzer.analyze("complex.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})  # compare different ligands as one
```

A bare string is read as an MDAnalysis selection, so name a single residue as a list. Ligand endpoints have kind `ligand` and part `whole`; a label from the dict form is in `endpoint.attributes["ligand_label"]`.

Ligand atom roles come from the ligand's bonds (from the topology, or guessed from distances) and its explicit hydrogens: N, O, or S with a hydrogen donates; O, and N without a hydrogen and with fewer than three neighbors, accept; ammonium, amidinium, guanidinium, and imidazolium nitrogens are positive; carboxylate, phosphate, and sulfonate oxygens are negative; planar 5- and 6-membered sp2 rings are aromatic; carbons bonded only to carbon and hydrogen, and Cl, Br, and I, are hydrophobic. Every detector, in both the detailed and fast paths, uses these roles. A warning appears when a ligand has halogens (halogen bonds are not detected), has no hydrogens, has a metal atom (metal coordination is not detected, so a named ion such as Mg²⁺ has only vdW contacts), or has topology charges that disagree with its charged groups. Nucleic acids use the roles in `kinship/chemistry/registry.py`, so protein–DNA/RNA contacts include hydrogen bonds, phosphate salt bridges, and π stacking with bases; their parts are backbone (`mc`) and base (`sc`). Ligand–nucleobase π stacking is not detected yet.

`result.without_ligands()`, and `without_ligands()` on `KINNetwork`, `KIFNetwork`, and `WatConNetwork`, return a copy without contacts that involve a named ligand, so one analysis can be compared with and without its ligands. In an aligned `KINNetwork`, a ligand is matched by its label (or residue name) and its protein partner by MSA column, so the same ligand contact is conserved across structures whatever the ligand's residue number; copies of a ligand in different chains stay separate. `WatConNetwork` counts water–ligand edges separately from water–macromolecule edges. `KINNetwork`, `KIFNetwork`, and `WatConNetwork` pass `ligands=` through to the analysis. `ProteinPathNetwork` adds named ligands as connecting nodes that are never ranked (see below). The fast trajectory path identifies residues by number, so a ligand must not share a residue number with a protein or nucleic-acid residue, or with another named ligand, there. PyMOL scripts select ligands by number, name, and chain; when KINSHIP assigned missing chains, load the `_prepped.pdb` or `_prepped.pqr` file it wrote.

### Shared networks

KIN-style comparison aligns the selected chain (a pairwise alignment for two structures, MUSCLE for more) and matches protein contacts by alignment column, so different residue numbering schemes still correspond. Waters match by position after superposition.

### Statistical analysis

Regression uses Pearson correlation and mutual information. Classification uses Jensen–Shannon distance and mutual information between exactly two states. Collective variables such as RMSD, distances, angles, dihedrals, and radius of gyration can be read from an MDAnalysis universe.

### Protein path communication

`ProteinPathNetwork` joins protein contacts and peptide bonds into one residue graph. You name the functional residues, such as an active site. Every other residue is scored by the share of shortest paths from distal residues to that site that pass through it. Contact occupancy and, optionally, residue motion correlation set the edge lengths. Random site sets give each score a p-value, and residues are labelled hubs, bottlenecks, or both.

### Visualization
- **PyMOL scripts**: Network visualization with proper coloring
- **Communication paths**: Toggleable paths into a site, with residue spheres colored by hub and bottleneck role
- **Conservation-weighted edges**: Visualize conservation scores
- **Water cluster sites**: Visualize conserved water clusters as distinct sites
- **SAPT0 coloring**: Color residues and ligand atoms by each AP-Net energy component

## Installation

### Requirements
- Python 3.10+
- MDAnalysis, NumPy, Pandas, SciPy, scikit-learn, NetworkX, Joblib
- MUSCLE, for aligned `KINNetwork` analysis (`conda install bioconda::muscle`)
- Optional: AP-Net (for ligand analysis) tensorflow

### Install from source

```bash
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP
pip install -e .
```

`KINNetwork.from_structures` and `KINNetwork.align()` align two structures with a pairwise BLOSUM62 alignment and three or more with MUSCLE. The pairwise alignment has free end gaps, so a shorter protein aligned to a longer homolog leaves the extra residues as one overhang; MUSCLE penalises end gaps and can scatter the shorter protein's ends across them. Pass `aligner="muscle"` to align two structures with MUSCLE anyway, or `aligner="structure"` to align by structure (CE on CA atoms) when the sequences are too divergent to align reliably. MUSCLE is looked up as `muscle_exe=` as given, then `PATH`, then the folder of the running Python (a conda environment's `bin`, even when the environment is not activated); when it is needed and missing, aligning raises an error. `kin.metadata["alignment_method"]` records which was used. That includes reusing a FASTA alignment with `MSAAligner().load(...)`, because `MSAAligner()` checks for MUSCLE when it is created. A `KINNetwork` that is never aligned does not need MUSCLE. HDF5 output needs `h5py`. Ligand energies need TensorFlow and AP-Net, which are loaded only when that analysis runs.

## Quick start

### Basic contact analysis

Collect all non-covalent interactions within a single structure.

```python
from kinship import ContactAnalyzer, InteractionType

# Create analyzer with binary scoring
analyzer = ContactAnalyzer(scoring="binary")

# Analyze a single structure
result = analyzer.analyze("protein.pdb")

print(f"Detected {result.n_interactions} interactions")

# Filter by interaction type
hbonds = result.filter_by_type([InteractionType.HBOND])
print(f"Hydrogen bonds: {hbonds.n_interactions}")

# Convert to DataFrame
df = result.to_dataframe()
```

### Basic trajectory analysis

Collect all non-covalent interactions for a simulation trajectory.

```python
from kinship.contacts import ContactAnalyzer

# Sigmoid scoring for continuous scores
analyzer = ContactAnalyzer(scoring="sigmoid")

# Analyze trajectory
result = analyzer.analyze(
    "protein.prmtop",
    "trajectory.dcd",
    stride=10  # Every 10th frame
)

# Filter by occupancy
high_occupancy = result.filter_by_occupancy(min_occupancy=0.5)
print(f"Contacts with >50% occupancy: {high_occupancy.n_interactions}")
```

### Shared networks

Create shared networks among related proteins or variants. Visualize conserved and unique interactions.

```python
from kinship.kin import KINNetwork

# Analyze each structure and align their chain A sequences with MUSCLE
kin = KINNetwork.from_structures(
    ["protein1.pdb", "protein2.pdb", "protein3.pdb"],
    chain="A",
    contact_analyzer_config={"scoring": "binary"},
)

# Contacts on the same MSA columns in ≥2 structures
shared = kin.shared_contacts(min_structures=2)

# Contacts present in every structure, numbered for protein1
conserved = kin.find_conserved_interactions(1.0, structure="protein1")

# Contacts present in ≥80% of structures
shared_80 = kin.find_conserved_interactions(0.8, structure="protein1")

# Export contacts in ≥80% of structures to PyMOL
kin.visualize("conserved.pml", structure="protein1", min_conservation=0.8)

# Export every contact, sized by conservation
kin.visualize("full_network.pml", structure="protein1", min_conservation=0.0)

# Export subtracted network
only_in_first = kin.subtract("protein1", "protein2")
only_in_first.visualize("only_in_protein1.pml")

# View summary
print(kin.summary(min_structures=2))
```

`chain` selects the sequence that is aligned. Structure IDs are the file stems unless you pass `names=[...]`. Once aligned, a contact is the pair of MSA columns of its two residues, whatever its interaction type; each structure's type is kept in `SharedContact.interaction_types`. Water contacts are left out of shared contacts (use `WatConNetwork` for conserved water sites). `min_structures` is an argument of `shared_contacts()`, `summary()`, and `to_dataframe()` (default 2). `visualize()` takes `min_conservation` (default `conserved_threshold`) and needs `structure=` once aligned; contacts that structure lacks are drawn on its residues at the same MSA columns.

`kin.subtract` subtracts two structures from that same alignment. The residue numbers in the PyMOL script belong to the structure that was subtracted from.

Contacts are detected with hard cutoffs, so a contact can be "missing" from the second structure only because the same residues sit a few hundredths of an Å past the cutoff there. Each subtracted protein contact has two extra columns. `b_distance` is the closest distance between the residues on the same MSA columns in the second structure, measured over the atoms the detector uses. `b_structure` names the structure it came from. Both are `None` when there is no structure file or a column is a gap. `tolerance=` (Å) drops van der Waals and hydrophobic contacts whose `b_distance` is within the detector cutoff plus `tolerance`. Hydrogen bonds, salt bridges, and aromatic contacts also depend on angles or chemistry and are never dropped.

```python
df = kin.subtract("protein1", "protein2").to_dataframe()
print(df[["res1", "res2", "type", "distance", "b_distance"]])

only_in_first = kin.subtract("protein1", "protein2", tolerance=0.5)
```

> **Protonate every structure the same way.** A hydrogen bond needs a donor–hydrogen–acceptor angle within 45° of linear, so it depends on where the hydrogens were placed. Structures protonated with different tools (for example AMBER `tleap` and `reduce`) can differ by 20–30° at the same heavy-atom geometry. The same contact is then a hydrogen bond in one structure and a van der Waals contact in the other, and `subtract` reports it as a difference.

To build the network by hand, or reuse an alignment you already have:

```python
from kinship.alignment.msa import MSAAligner

kin = KINNetwork("homologs")
kin.add_structure("protein1", topology="protein1.pdb")
kin.add_structure("protein2", topology="protein2.pdb")
kin.align(chain="A")                                    # two structures: pairwise alignment
# kin.align(chain="A", aligner="muscle")               # or MUSCLE
# kin.align(chain="A", aligner="structure")            # or by structure (CE), for divergent sequences
# kin.align(chain="A", msa=MSAAligner().load("family.fasta"))  # or a precomputed MSA (MUSCLE must still be installed)
```

Sequences are read with MDAnalysis, so any topology works. `chain` picks the chain; a file without chain IDs uses every protein residue. `selections={"id": "resid 1:250"}` (or a list of selections, joined in order) aligns other residues, for example a dimer's ligand-bound subunit first.

To compare two structures or simulations side by side, including ones from MD topologies (prmtop, psf, tpr), use `compare()`. It gives one row per aligned contact with the residues, type, and occupancy in each structure, where the contact occurs (`present_in`: `"both"`, `"hs only"`, ...), and whether the type changed. `subtract()` writes the contacts missing from the other structure, water sites included:

```python
kin = KINNetwork("hs_vs_mtb")
kin.add_result("hs", hs_result)          # e.g. WatConNetwork or ContactAnalyzer results
kin.add_result("mtb", mtb_result)
kin.align(selections={                   # optional: residues to align, in order
    "hs": ["resid 250:498", "resid 1:249"],
    "mtb": ["resid 1:256", "resid 257:514"],
})
table = kin.compare()                     # pandas DataFrame
kin.subtract("hs", "mtb", match_type=False).visualize("hs_only.pml")
```

### KIN networks without alignment

Without `align()`, `KINNetwork` matches contacts by exact endpoint identity: residue name, number, chain, main chain or side chain, and interaction type. MUSCLE is not needed. Use this for structures that already share residue numbering, such as an ensemble of one protein.

```python
from kinship.kin import KINNetwork

kin = KINNetwork()
kin.add_structure("protein1", topology="protein1.pdb")
kin.add_structure("protein2", topology="protein2.pdb")

conserved = kin.find_conserved_interactions(min_conservation=0.8)
kin.visualize("kin_conserved.pml")
```

### Water networks

WatCon compares water sites across static structures and can rank water contacts along a trajectory.

```python
from kinship.watcon import WatConNetwork

watcon = WatConNetwork()
watcon.add_structure("prot1", topology="prot1.pdb")
watcon.add_structure("prot2", topology="prot2.pdb")

sites = watcon.find_conserved_water_sites(min_conservation=0.5)
for site_id, site in sites.items():
    print(site_id, site.center, f"occupancy={site.occupancy:.2f}")

watcon.visualize("water_network.pml")
```

Static structures are superposed onto the first structure before sites are clustered. Waters within 1.5 Å belong to the same site, and a site needs at least 10 waters by default. These defaults can be altered via `analyze_spatial_conservation(min_samples=...)`. Hydrogens are required
to be added to all files.

To rank water contacts against a trajectory observable:

```python
import MDAnalysis as mda
from kinship.analysis.collective_variables import extract_rmsd

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe)[::10]

watcon = WatConNetwork()
watcon.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    target_type='continuous',
    stride=10,
    water_mode='clustered'
)

# KIF-style scoring for water sites
importance = watcon.calculate_water_importance_scores(method="mutual_info")

# WatCon-style scoring for residue water interactions
solvation = watcon.get_per_residue_hydration()

print(importance)
print(solvation)
```

`target_values` must contain one value for each analyzed frame.

### Regression analysis (KIF Style)

Identify interactions correlated with conformational changes.

```python
import MDAnalysis as mda
from kinship.contacts import ContactAnalyzer
from kinship.analysis import RegressionAnalyzer
from kinship.analysis.collective_variables import extract_rmsd

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("protein.prmtop", "trajectory.dcd", stride=10)

# Extract collective variable
universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe, selection="protein and name CA")[::10]

# Regression analysis
regression = RegressionAnalyzer(contact_result=result, target_values=rmsd)
correlations = regression.calc_linear_correlation()
mutual_info = regression.calc_mutual_information()

# Print top 10 scores
for name, score in regression.get_top_interactions(n=10, method="correlation"):
    print(f"{name}: r = {score:+.4f}")
```

### Classification analysis (KIF-style)

Identify interactions that discriminate between conformational states:

```python
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

# Analyze trajectories for each conformational state
analyzer = ContactAnalyzer(scoring="sigmoid")
state_a = analyzer.analyze("stateA.prmtop", "stateA.dcd")
state_b = analyzer.analyze("stateB.prmtop", "stateB.dcd")

# Classification analysis
classifier = ClassificationAnalyzer(
    results={"StateA": state_a, "StateB": state_b},
    class_names=["StateA", "StateB"],
)

# Calculate Jensen-Shannon distance (measures distribution divergence)
for name, score in classifier.get_top_interactions(n=10, method="js_distance"):
    print(f"{name}: JS = {score:.4f}")
```

### KIF networks

`KIFNetwork` ranks trajectory contacts against a collective variable.

```python
import MDAnalysis as mda
from kinship.kif import KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe)[::10]

kif = KIFNetwork()
kif.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    stride=10,
)
importance = kif.calculate_importance_scores(method="mutual_info")
for name, score in kif.get_top_interactions(n=10):
    print(f"{name}: {score:.4f}")
kif.visualize("kif_importance.pml")
```

### Simple graph theory analysis

Basic graph theory metrics can be computed for `KINNetwork`, `KIFNetwork`, and `WatConNetwork`. Node identifiers are `NAME-NUMBER-CHAIN`. Path length is the number of hops. Graph entropy is the Shannon entropy of the degree distribution.

```python
import MDAnalysis as mda
from kinship.kin import KINNetwork
from kinship.kif import KIFNetwork
from kinship.watcon import WatConNetwork
from kinship.analysis.collective_variables import extract_rmsd

kin = KINNetwork()
kin.add_structure("protein1", topology="protein1.pdb")
kin.add_structure("protein2", topology="protein2.pdb")

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe)[::10]
kif = KIFNetwork()
kif.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    stride=10,
)

watcon = WatConNetwork()
watcon.add_structure("prot1", topology="prot1.pdb")
watcon.add_structure("prot2", topology="prot2.pdb")

residues = ["ALA-10-A", "SER-25-A", "ASP-40-A"]
for network in (kin, kif, watcon):
    print(network.name)
    for source, target in zip(residues, residues[1:]):
        path = network.get_shortest_path(source, target)
        print(f"{source} -> {target}: {len(path) - 1} hops")
    graph = network.to_networkx()
    for node_id in residues:
        print(f"{node_id}: degree {graph.degree(node_id)}")
    print(f"Graph entropy: {network.get_entropy():.3f}")
```

### Protein path communication

`ProteinPathNetwork` finds the residues that carry communication from distal parts of a protein to a functional site. Nodes are protein residues from the topology. Edges are protein–protein contacts plus peptide bonds, so paths can follow the chain as well as cross through space. `communication_profile` scores every residue on the full graph.

#### From a single structure

```python
from kinship.protein_path import ProteinPathNetwork

network = ProteinPathNetwork.from_structure("protein.pdb")

site = [181, 215]                          # residue numbers, node ids, or (chain, number)
profile = network.communication_profile(site, n_null=100, seed=0)
print(profile[profile["role"] != "other"].head(10))

for path in network.communication_paths(site, top_n=5):
    print(" -> ".join(path))

network.visualize("site", sinks=site, profile=profile, top_n=10)
```

A bare residue number matches that residue in every chain. Use `("A", 181)` to pick one chain.

Ligands are left out unless named. With `ligands=`, each named ligand is a node that paths can pass through and that can be a sink, but only protein residues are ranked: ligands get no row in `rank_nodes()` or `communication_profile()`, are not sources, and get no sphere in PyMOL.

```python
network = ProteinPathNetwork.from_structure("complex.pdb", ligands=["GTP", "MG"])
profile = network.communication_profile(sinks=["GTP"], n_null=100, seed=0)   # "GTP" or "GTP-179-A"
```

#### From a trajectory

Contact occupancy and residue motion correlation both set the edge lengths. Save the correlation matrix so later runs skip that step.

```python
import pandas as pd
from kinship.protein_path import ProteinPathNetwork

network = ProteinPathNetwork.from_structure(
    "protein.prmtop",
    trajectory="trajectory.dcd",
    stride=10,                             
    n_jobs=4,
    min_occupancy=0.25,                    # keep contacts present in at least 25% of frames
    exclude_types=None,                    # ("vdw",) drops van der Waals and generic contacts
)

correlation = network.add_motion_correlation(stride=10, method="pearson")   # or "mi"
correlation.to_csv("correlation.csv")     

site = [181, 215]
profile = network.communication_profile(
    site,
    tolerance=0.1,                         # also credit near-shortest paths
    n_null=100,
    null="random",                         # or "compact" for clustered random sites
    seed=0,
)
profile.to_csv("communication.csv", index=False)
network.visualize("site", sinks=site, profile=profile, tolerance=0.1, top_n=10)
```

To reuse contacts you already computed, pass them as the second argument: `ProteinPathNetwork.from_structure("protein.prmtop", ContactResult.load("contacts.h5"), trajectory="trajectory.dcd")`. The trajectory is then only used for motion correlation.

Pass the same `tolerance` and `weighted` values to `communication_profile`, `communication_paths`, and `visualize`. Passing `profile=` lets the PyMOL roles use the same p-values as the table.

#### How the score works

- **Edge lengths.** A contact edge has length `1 - ln(occupancy)` and a peptide bond has length 1. A path's length is then its number of steps minus the log of the product of its occupancies. `weighted=False` counts steps instead.
- **Motion coupling.** After `add_motion_correlation`, every edge has length `1 - ln(occupancy * |C_ij|)`. `C_ij` is the Pearson correlation of Cα fluctuations after each frame is aligned to the average structure. Peptide bonds use occupancy 1, so they are penalized too when the two residues do not move together. With `method="mi"`, `|C_ij|` is replaced by the generalized correlation `r_ij = sqrt(1 - exp(-2 I_ij / 3))`, where `I_ij` is the Gaussian mutual information between the two residues' 3D fluctuations (Lange & Grubmüller, 2006). Pearson correlation only sees motion along the same direction. `r_ij` also counts residues that move together along perpendicular directions. It needs at least 7 frames and has a small positive bias, about `9 / (2 * frames)` nats, for residues that do not move together.
- **Sources and sinks.** The site residues are the sinks. Every other residue is a source, weighted by its distance to the nearest sink divided by the largest such distance, so distal residues count most.
- **Score.** `betweenness_st` is the weighted fraction of source-to-sink shortest paths that pass through a residue. Tied paths share the credit. This is shortest-path betweenness restricted to sources and targets (Brandes, 2008).
- **Near-optimal paths.** With `tolerance`, a step counts when it is at most `tolerance` longer than the best step into the same residue, so a k-step path is at most `k * tolerance` longer than the shortest. `tolerance=0.1` treats a step as tied when its occupancy (times coupling) is at least `e^-0.1 ≈ 0.90` of the best step's. It must be below 1.
- **Significance.** `z` and `p` compare each score with scores for `n_null` random sink sets of the same size. The smallest possible `p` is `1 / (n_null + 1)`.
- **Roles.** Following Yu et al. (2007), a hub has contact degree (peptide bonds excluded) in the top 20% (`hub_quantile`). A bottleneck has `p < alpha` (default 0.05). Roles are `hub_bottleneck`, `bottleneck`, `hub`, `sink`, and `other`.

#### Output

| Column | Meaning |
|---|---|
| `node_id` | Residue as `NAME-NUMBER-CHAIN` |
| `class` | Edge types on the residue: `contact_only`, `covalent_only`, `both`, or `isolated` |
| `degree`, `contact_degree` | Number of neighbors, over all edges and over contact edges only |
| `dist_to_sink` | Weighted distance to the nearest sink; `inf` when the site cannot be reached |
| `source_weight` | Weight of the residue as a source, from 0 to 1 |
| `betweenness_st` | Weighted fraction of source-to-sink paths through the residue |
| `z`, `p` | Comparison with random sink sets |
| `role` | `hub_bottleneck`, `bottleneck`, `hub`, `sink`, or `other` |

`visualize("site", sinks=...)` writes three PyMOL scripts into `visualization/`:

| File | Contents |
|---|---|
| `site_communication_interactions.pml` | One group per path, `path_0001` onward, from the most distal residues to their nearest sink. Paths load hidden; show one with `enable path_0001`. Peptide steps are black and contacts keep their type color. |
| `site_betweenness_st_residues.pml` | Spheres sized by `betweenness_st` |
| `site_contact_degree_residues.pml` | Spheres sized by contact degree |

Spheres are colored by role: hub–bottleneck orange, bottleneck red, hub blue, sink green, and other gray. Sinks always have a fixed size and are left out of the size scale. Each role has a PyMOL selection, such as `bottleneck_residues`.

Residues next to the site usually score high because every path must enter through them. Significant residues two or more steps from the site, and residues that stay significant with `null="compact"`, are the stronger results.

### Network operations

These operations match residue numbers. They accept `ContactResult` objects and KIN, KIF, and WatCon networks. Use `KINNetwork.subtract` when the structures were aligned and may use different numbering.

```python
from kinship.visualization import (
    add_networks,
    intersect_networks,
    subtract_networks,
    symmetric_difference,
)

unique_to_a = subtract_networks(result_a, result_b, name_a="A", name_b="B")
common = intersect_networks(result_a, result_b, result_c)
combined = add_networks(result_a, result_b, result_c)
either = symmetric_difference(result_a, result_b, name_a="A", name_b="B")

unique_to_a.visualize("unique_to_a.pml")
print(unique_to_a.summary())
```

### Ligand interaction analysis

`LigandInteractionAnalyzer` uses AP-Net to split each protein–ligand contact into SAPT0 energy components (electrostatics, exchange, induction, dispersion) in kcal/mol.

**Single structure**

```python
from kinship.ligand import LigandInteractionAnalyzer

analyzer = LigandInteractionAnalyzer()   # loads the AP-Net models
result = analyzer.analyze_pdb("complex.pdb", ligand_resname="LIG")
print(result.summary())

for contact in result.get_top_interactions(n=10):
    print(f"{contact.residue_id}: {contact.total_energy:.2f} kcal/mol "
          f"(elst {contact.elst:.2f}, disp {contact.disp:.2f})")
```

**Trajectory**

```python
result = analyzer.analyze_trajectory(
    "complex.prmtop", "complex.xtc",
    ligand_resname="LIG",
    ligand_resid=301,              # which copy, when there is more than one
    stride=50,                     # frames 0, 50, 100, ...
    snapshot_dir="snapshots_301",  # keep the frame PDBs (temporary if None)
)
print(result.summary())
result.frame_energies.to_csv("LIG_301_frames.csv", index=False)
```

Each sampled frame is written to a PDB of the whole structure (without waters) and analyzed separately, one after another. The result holds the mean over those frames. A contact missing from a frame counts as 0 in that frame. `occupancy` on each contact is the fraction of frames with it. `frame_energies` has one row per frame and residue. Each frame runs the full AP-Net ensemble, so time one frame before choosing a stride.

**PyMOL scripts**

```python
paths = result.visualize("results/site.pml")
# results/visualization/site_sapt_{elst,exch,ind,disp,total}.pml
```

Each script colors residues and ligand atoms by one SAPT0 component: red is attractive (−5 kcal/mol), gray is 0, and blue is repulsive (+5 kcal/mol). The view zooms to the ligand and shows residues within 5 Å as sticks. Load the analyzed structure in PyMOL (a snapshot PDB for a trajectory), then run one script, for example `@results/visualization/site_sapt_elst.pml`. `scale=`, `components=`, and `nearby=` change the color range, the scripts written, and the stick radius.

**What is included**

- Only protein residues are paired with the ligand. Ions, cofactors, other ligand copies, and waters within the binding site are left out and listed in the summary.
- AP-Net models H, C, N, O, F, and S only. Atoms of other elements (P, Cl, metals) are left out of every energy, and a warning lists them.
- The structure must contain hydrogens.

**LigandInteractionAnalyzer or WatConNetwork with a ligand**

Both can analyze a protein–ligand complex, but they measure different things and are run separately.

| | `LigandInteractionAnalyzer` | `WatConNetwork` with a ligand |
|---|---|---|
| Measures | SAPT0 interaction energy (kcal/mol) from AP-Net | Geometric contacts (hydrogen bonds, van der Waals, ...) |
| Partners of the ligand | Protein residues only | Waters and water sites; on a trajectory also protein residues |
| Waters | Left out | The main subject |
| Trajectory score | Mean energy over sampled frames, absent = 0 | Occupancy: fraction of frames with the contact |
| Speed | AP-Net on each sampled frame (seconds per frame) | Every frame, fast |
| PyMOL output | `result.visualize()`: structure colored by energy | `watcon.visualize()`: contact dashes and site spheres |

To follow waters around the ligand, center the WatCon analysis on it:

```python
from kinship.watcon import WatConNetwork

watcon = WatConNetwork("complex")
watcon.add_structure(
    "complex",
    topology="complex.prmtop",
    trajectory="complex.xtc",
    water_mode="clustered",
    ligands=["LIG"],
    active_region="resname LIG",
    active_region_radius=6.0,
)
watcon.visualize("results/waters.pml")
```

The active region limits the waters only: protein and ligand contacts cover the whole system. Pass `water_contacts_only=True` to keep only contacts with waters. In PyMOL, `Water_Interactions` and `Solute_Interactions` are separate groups, so the water contacts can be toggled on their own.

Run both for a full picture of a binding site: AP-Net energies for the direct protein contacts and WatCon for the water network around the ligand.

AP-Net runs only when `LigandInteractionAnalyzer` is called. To use its contacts in KIN, KIF, or network operations, merge `result.to_contact_result()` into a geometric result; the AP-Net contacts replace the geometric ligand–protein contacts. See `docs/user-guide/ligand-integration.md`.

## Saving and loading contacts

Save a `ContactResult` with `result.save()` and read it back with `ContactResult.load()`. The format follows the file extension: `.json`, `.pkl`, or `.h5`.

```python
from kinship import ContactAnalyzer, ContactResult

# Create analyzer with binary scoring
analyzer = ContactAnalyzer(scoring="binary")

# Analyze a single structure
result = analyzer.analyze("protein.pdb")

# Save contacts
result.save("contacts.h5")

# Load contacts
result = ContactResult.load("contacts.h5")
```

## Architecture

The most used classes import from `kinship` itself: `ContactAnalyzer`, `ContactResult`, `InteractionType`, `Interaction`, `Endpoint`, `MoleculeKind`, `InteractionNetwork`, `KINNetwork`, `KIFNetwork`, `WatConNetwork`, and `ProteinPathNetwork`. Import everything else from the subpackage that holds it, for example `from kinship.analysis import RegressionAnalyzer`.

| Subpackage | Main imports | Purpose |
|---|---|---|
| `kinship.contacts` | `ContactAnalyzer`, `BinaryScorer`, `SigmoidScorer`, `load_legacy`, `load_kin_pdb`, `load_kin_md`, `load_kif` | Detect contacts in structures and trajectories; read KIN/KIF files |
| `kinship.analysis` | `RegressionAnalyzer`, `ClassificationAnalyzer`; collective variables from `kinship.analysis.collective_variables` | Rank contacts against a collective variable or between two states |
| `kinship.kin` | `KINNetwork`, `SharedContact` | Conserved contacts across structures, matched by MSA column |
| `kinship.kif` | `KIFNetwork` | Importance of contacts along a trajectory |
| `kinship.watcon` | `WatConNetwork`, `WaterAnalysisSummary`, `WaterCommonalityResult` | Water contacts, network metrics, and conserved sites |
| `kinship.water` | `WaterSite`, `WaterSiteResult` | Water sites from structures and trajectories (coordinates, clustering, density, water-count limit) |
| `kinship.protein_path` | `ProteinPathNetwork` | Residues that relay paths from distal residues to a functional site |
| `kinship.ligand` | `LigandInteractionAnalyzer`, `LigandInteractionResult` | AP-Net SAPT0 protein–ligand energies |
| `kinship.alignment` | `MSAAligner`, `ResidueMapper`, `superpose`, `fit` | MUSCLE alignment, residue mapping, superposition |
| `kinship.visualization` | `subtract_networks`, `intersect_networks`, `add_networks`, `symmetric_difference`, `write_dual_pymol`, `export_sapt_to_pymol` | Set operations on networks and PyMOL script writers |
| `kinship.preparation` | `prep_topology.labelled_universe`, `prep_topology.coordinate_file` | Chain IDs and prepped PDB/PQR files |
| `kinship.chemistry` | `PROTEIN_RESIDUE_NAMES`, `DEFAULT_CHEMISTRY`, `CustomResidue` | Residue names and chemistry used by the detectors. Custom residues are listed in `custom_residues.py` |
| `kinship.core` | `ContactResult`, `InteractionType`, `InteractionNetwork`, `Interaction`, `Endpoint` | Contact results and their serialization, interaction types, the network base class, and a contact with its two endpoints |

`KINNetwork`, `KIFNetwork`, `WatConNetwork`, and `ProteinPathNetwork` extend `InteractionNetwork`. Each writes its PyMOL scripts with `visualize()`, as do `LigandInteractionResult` and the results of the network set operations. Network `visualize()` methods return the paths they wrote.

## Comparison

| Feature | KIN | KIF | WatCon | KINSHIP |
|---|---|---|---|---|
| Contact detection | MDAnalysis | PyContact | Water hydrogen bonds | MDAnalysis, fast or detailed |
| Interaction types | 6 | 4 | Water contacts | 6 protein types, plus base pairing and stacking |
| Scoring | Binary | Continuous | Continuous | Binary or continuous |
| MSA conservation | Yes | — | — | Yes |
| Conserved water sites | — | — | Yes | Yes |
| Regression and classification | — | Yes | — | Yes |
| Network set operations | Manual | Manual | — | Built in |
| Ligand SAPT0 | — | — | — | AP-Net |
| Hub and bottleneck roles | — | — | — | Yes |

## Citation

If you use KINSHIP in your research, please cite:

**For KIN functionality:**
> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks: Identifying Evolutionarily Conserved Non-Covalent Interaction Networks Across Protein Families"

**For KIF functionality:**
> Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes"

**For WatCon functionality:**
> Brownless, A-L. R. Harrison-Rawn, T., & Kamerlin, S. C. L.; "WatCon: A Python Tool for Analysis of Conserved Water Networks Across Protein Families."

**For protein path communication, the methods build on:**
> Brandes, U. "On variants of shortest-path betweenness centrality and their generic computation." *Social Networks* 30, 136–145 (2008).

> Yu, H., Kim, P. M., Sprecher, E., Trifonov, V., & Gerstein, M. "The importance of bottlenecks in protein networks: correlation with gene essentiality and expression dynamics." *PLoS Computational Biology* 3, e59 (2007).

> Lange, O. F., & Grubmüller, H. "Generalized correlation for biomolecular dynamics." *Proteins* 62, 1053–1061 (2006).
