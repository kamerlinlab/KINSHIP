# Quick start

One short example for each analysis, with what it prints. Each links to the
user-guide page that covers it fully. Check
[Preparing your system](preparing-inputs.md) first: structures need hydrogens,
trajectories need whole molecules, and ligands must be named.

File names are placeholders: `complex.pdb` is a protein–ligand structure,
`protein.prmtop` and `trajectory.dcd` a simulation, and `structures/` a folder
of related structures. The printed output shown comes from the test systems in
the repository: the small GTPase Rheb with GTP (`tests/1XTS_with_H.pdb`) and the adenylate kinase
trajectory from MDAnalysisTests, whose chain is named `AKeco`.

## Contacts in a structure

```python
from kinship import ContactAnalyzer, InteractionType

analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze("complex.pdb", ligands=["ATP"])

print(result.n_interactions)
hbonds = result.filter_by_type([InteractionType.HBOND])
df = result.to_dataframe()
df.to_csv("contacts.csv", index=False)
```

Each row of the DataFrame is one contact:

```text
         contact_id  res1_name  res1_num res2_name  res2_num interaction_type res1_part res2_part  distance  occupancy
   PRO2-GLN52_hbond        PRO         2       GLN        52            hbond        mc        sc     2.592        1.0
 SER16-GTP179_hbond        SER        16       GTP       179            hbond        mc     whole     3.495        1.0
```

`res1_part` and `res2_part` say which part of each residue is in contact:
main chain (`mc`), side chain (`sc`), both (`wc`), or a whole ligand
(`whole`). More:
[Contact analysis](../user-guide/contacts.md).

## Contacts along a trajectory

```python
analyzer = ContactAnalyzer(scoring="sigmoid")
traj = analyzer.analyze("protein.prmtop", "trajectory.dcd", stride=10, n_jobs=4)

stable = traj.filter_by_occupancy(min_occupancy=0.5)   # present in ≥50% of frames
occupancy = traj.get_occupancies()
traj.save("contacts.h5")
```

Sigmoid scoring gives every contact a continuous score on each analyzed frame,
and occupancy is the fraction of frames where the score is above zero. The
default fast path needs a topology with charges. More:
[Trajectory analysis](../user-guide/trajectory.md),
[Saving and loading](../user-guide/saving-loading.md).

## Shared networks (KIN)

```python
from kinship import KINNetwork

kin = KINNetwork.from_structures(["protein1.pdb", "protein2.pdb", "protein3.pdb"], chain="A")

conserved = kin.find_conserved_interactions(0.8, structure="protein1")   # in ≥80% of structures
only_in_1 = kin.subtract("protein1", "protein2")
print(kin.summary())

kin.visualize("conserved.pml", structure="protein1", min_conservation=0.8)
only_in_1.visualize("only_in_protein1.pml")
```

The chain A sequences are aligned (pairwise for two structures, MUSCLE for
more), and contacts are matched by alignment column, so structures with
different residue numbering still correspond. `structure="protein1"` reports
contacts in protein1's numbering. More: [Shared networks](../user-guide/kin.md).

## Key interactions (KIF)

```python
import MDAnalysis as mda
from kinship import KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

rmsd = extract_rmsd(mda.Universe("protein.prmtop", "trajectory.dcd"))[::10]   # one value per analyzed frame

kif = KIFNetwork()
kif.add_trajectory("protein.prmtop", "trajectory.dcd", target_values=rmsd, stride=10)
kif.calculate_importance_scores(method="mutual_info")
for name, score in kif.get_top_interactions(n=3):
    print(f"{name}: {score:.3f}")
kif.visualize("kif_importance.pml")
```

Contacts are named by their interaction key (endpoints, type, and parts):

```text
protein|ARG|206|AKeco|None::protein|GLU|210|AKeco|None::saltbridge::sc-sc: 0.366
protein|ARG|2|AKeco|None::protein|PHE|81|AKeco|None::vdw::sc-sc: 0.349
protein|VAL|59|AKeco|None::protein|VAL|64|AKeco|None::hydrophobic::sc-sc: 0.294
```

The target must have one value per analyzed frame, hence `[::10]` to match
`stride=10`. To rank contacts that separate two states instead, use
`ClassificationAnalyzer`. More: [Key interactions](../user-guide/kif.md).

## Water networks (WatCon)

```python
from pathlib import Path
from kinship import WatConNetwork

watcon = WatConNetwork()
for pdb in sorted(Path("structures").glob("*.pdb")):
    watcon.add_structure(pdb.stem, topology=str(pdb))

sites = watcon.find_conserved_water_sites(min_conservation=0.5)
for site_id, site in sites.items():
    print(site_id, site.center, f"occupancy={site.occupancy:.2f}")
hydration = watcon.get_per_residue_hydration()
watcon.visualize("water_network.pml")
```

The structures are superposed onto the first, and their water oxygens are
clustered into sites. A site needs at least 10 waters by default, so this works
best with ten or more structures. `occupancy` is the fraction of structures
with a water at the site. More: [Water networks](../user-guide/watcon.md).

## Protein paths (PPN)

```python
from kinship import ProteinPathNetwork

network = ProteinPathNetwork.from_structure(
    "protein.prmtop", trajectory="trajectory.dcd", stride=10, min_occupancy=0.25
)
network.add_motion_correlation(stride=10)

site = [13, 88, 123]
profile = network.communication_profile(site, n_null=100, seed=0)
print(profile.head())
network.visualize("site", sinks=site, profile=profile, top_n=10)
```

Every residue outside the site is scored by the share of shortest paths from
distal residues into the site that pass through it, and compared with random
sites:

```text
      node_id class  degree  contact_degree  dist_to_sink  source_weight  betweenness_st     z     p           role
ILE-120-AKeco  both      10               8         1.443          0.142           0.281 6.432 0.010 hub_bottleneck
  LEU-5-AKeco  both       9               7         1.996          0.197           0.259 0.404 0.317          other
```

More: [Protein paths](../user-guide/protein-path.md).

## Next steps

- [Ligands](../user-guide/ligands.md): ligand contacts in every analysis, and
  AP-Net interaction energies.
- [Network operations](../user-guide/network-operations.md): compare networks
  and compute graph metrics.
- [Visualization](../user-guide/visualization.md): load the PyMOL scripts.
- [Combined workflows](../examples/combined-workflows.md): KIN, KIF, and
  WatCon on one system.
