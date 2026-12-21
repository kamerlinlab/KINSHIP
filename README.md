# KINSHIP: Key Interactions Networks for Structural and Hydration Influences in Proteins


<p align="center">
  <img src="docs/images/kinship_toc.png" alt="KINSHIP: a protein surrounded by water molecules, branching into KIF, KIN, WatCon, and PPN" width="400">
</p>

KINSHIP analyzes non-covalent interaction networks in macromolecules, including proteins, nucleic acids, including nearby waters and
ligands. It combines functionality from
[KIN (Key Interaction Networks)](https://github.com/kamerlinlab/KIN),
[KIF (Key Interactions Finder)](https://github.com/kamerlinlab/KIF), and
[WatCon](https://doi.org/10.1021/jacsau.5c00447) together into one unified software for comprehensive interaction analysis.

**Documentation: <https://kamerlinlab.github.io/KINSHIP/>**

| Analysis | What it finds | Origin |
|---|---|---|
| Contact analysis | Non-covalent contacts in a structure or trajectory, scored per frame | Core |
| Shared networks | Contacts conserved across homologs, matched by alignment column | KIN |
| Key interactions | Contacts that track a collective variable, or separate two states | KIF |
| Water networks | Water contacts, hydration, and water sites conserved across structures | WatCon |
| Protein paths (PPN) | Residues that relay communication from distal sites to a functional site | New |
| Ligand energies | Protein–ligand contacts split into SAPT0 energy components with AP-Net | New |
| Network operations | Union, intersection, and difference of networks, alignment-aware | New |

## What's new

- **All-in-one use.** Protein, nucleic
  acid, named ligands, waters, and water sites are endpoints of one unified contact
  model, so results from every analysis can be compared, combined, and
  subtracted.
- **Faster contact calculation.** A vectorized trajectory mode scores salt
  bridges, hydrogen bonds, hydrophobic, π–π, and cation–π contacts on every
  frame, and runs across processes with `n_jobs`.
- **Nucleic acid support.** Previously only protein (and, in WatCon, water)
  residues were analyzed. DNA and RNA are now analyzed in contacts and in KIN,
  KIF, and WatCon networks, with base pairing and base stacking, and their
  contacts with protein, ligands, and waters.
- **Ligands.** Ligand chemistry is now supported.
- **Water sites as pseudo-residues.** Water contacts can be scored by
  individual water molecule or by density-grid hotspot site. Sites act as
  pseudo-residues, so they are scored, ranked, and compared like any residue.
- **Graph metrics for every network.** WatCon's graph metrics (characteristic
  path length, clustering coefficient, graph entropy, shortest paths) now work
  on KIN, KIF, and WatCon networks alike.
- **Consistent visualization.** PyMOL output uses the same format and colors
  for every network; KIN and KIF previously colored contacts differently.
- **Protein path networks (PPN).** Shortest-path betweenness from distal
  residues to a site, with significance against random sites, and hub and
  bottleneck roles.
- **Dedicated plotting module.** KINSHIP has extra modules for plotting built
  into kinship.visualization(), allowing for users to perform first-pass analyses
  on ContactResult objects. Current options are residue-residue contact heatmaps and 
  contact-CV correlation plots.
- **Alignment by sequence or structure.** Pairwise, MUSCLE, or CE structural
  alignment for comparing homologs.
- **Modularity.** KINSHIP is split into modules by task, for readability and
  maintenance.

## Installation

```bash
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP
conda create -n kinship python=3.10
conda activate kinship
conda install -c conda-forge mdanalysis
conda install -c bioconda muscle      # for aligning three or more structures
pip install -e .
```

Optional: `h5py` for `.h5` results, and TensorFlow for AP-Net ligand energies.
See [Installation](https://kamerlinlab.github.io/KINSHIP/getting-started/installation/).

## Before you run

- **Add hydrogens.** Hydrogen bonds are detected from the donor–hydrogen–acceptor
  angle; a structure without hydrogens is rejected. Protonate every structure
  you compare with the same tool.
- **Make molecules whole.** Fix periodic boundaries first (`gmx trjconv -pbc mol`,
  cpptraj `autoimage`). Split molecules give wrong contacts **without an error**.
- **Name ligands.** Only ligands passed with `ligands=["ATP"]` are analyzed.
- **Use a topology with charges for trajectories** (prmtop, tpr, psf, ...), or
  pass `fast=False`.

Details: [Preparing your system](https://kamerlinlab.github.io/KINSHIP/getting-started/preparing-inputs/).

## Quick examples

### Contacts

```python
from kinship import ContactAnalyzer, InteractionType

# One structure: present (1) or absent (0)
analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze("complex.pdb", ligands=["ATP"])
hbonds = result.filter_by_type([InteractionType.HBOND])
result.to_dataframe().to_csv("contacts.csv", index=False)

# A trajectory: a continuous score on every analyzed frame
analyzer = ContactAnalyzer(scoring="sigmoid")
traj = analyzer.analyze("protein.prmtop", "trajectory.dcd", stride=10, n_jobs=4)
stable = traj.filter_by_occupancy(min_occupancy=0.5)
traj.save("contacts.h5")
```

[Contact analysis](https://kamerlinlab.github.io/KINSHIP/user-guide/contacts/) ·
[Trajectory analysis](https://kamerlinlab.github.io/KINSHIP/user-guide/trajectory/)

### Shared networks (KIN)

```python
from kinship import KINNetwork

kin = KINNetwork.from_structures(["protein1.pdb", "protein2.pdb", "protein3.pdb"], chain="A")

conserved = kin.find_conserved_interactions(0.8, structure="protein1")  # in ≥80% of structures
only_in_1 = kin.subtract("protein1", "protein2")                        # in protein1 only
print(kin.summary())

kin.visualize("conserved.pml", structure="protein1", min_conservation=0.8)
only_in_1.visualize("only_in_protein1.pml")
```

[Shared networks](https://kamerlinlab.github.io/KINSHIP/user-guide/kin/)

### Key interactions (KIF)

```python
import MDAnalysis as mda
from kinship import KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

# One target value per analyzed frame
rmsd = extract_rmsd(mda.Universe("protein.prmtop", "trajectory.dcd"))[::10]

kif = KIFNetwork()
kif.add_trajectory("protein.prmtop", "trajectory.dcd", target_values=rmsd, stride=10)
kif.calculate_importance_scores(method="mutual_info")
for name, score in kif.get_top_interactions(n=10):
    print(f"{name}: {score:.3f}")
kif.visualize("kif_importance.pml")
```

To rank contacts that separate two states, use `ClassificationAnalyzer`.
[Key interactions](https://kamerlinlab.github.io/KINSHIP/user-guide/kif/)

### Water networks (WatCon)

```python
from pathlib import Path
from kinship import WatConNetwork

watcon = WatConNetwork()
for pdb in sorted(Path("structures").glob("*.pdb")):   # structures with crystal waters
    watcon.add_structure(pdb.stem, topology=str(pdb))

# Structures are superposed onto the first; a site needs ≥10 waters by default
sites = watcon.find_conserved_water_sites(min_conservation=0.5)
for site_id, site in sites.items():
    print(site_id, site.center, f"occupancy={site.occupancy:.2f}")
watcon.visualize("water_network.pml")
```

[Water networks](https://kamerlinlab.github.io/KINSHIP/user-guide/watcon/)

### Protein paths (PPN)

```python
from kinship import ProteinPathNetwork

network = ProteinPathNetwork.from_structure(
    "protein.prmtop", trajectory="trajectory.dcd", stride=10, min_occupancy=0.25
)
network.add_motion_correlation(stride=10)

site = [13, 88, 123]                                     # functional residues
profile = network.communication_profile(site, n_null=100, seed=0)
print(profile[profile["role"] != "other"].head(10))     # hubs and bottlenecks
network.visualize("site", sinks=site, profile=profile, top_n=10)
```

[Protein paths](https://kamerlinlab.github.io/KINSHIP/user-guide/protein-path/)

### Contact-CV correlation plot
```python
from MDAnalysis import Universe
from kinship.analysis import RegressionAnalyzer
from kinship.core.contact_result import ContactResult
from kinship.analysis.collective_variables import extract_distance
from kinship.visualization import plot_contact_correlations

universe = Universe("protein.pdb", ["trajectory1.xtc", "trajectory2.xtc", "trajectory3.xtc"])
result = ContactResult.load("contacts.h5")
cv = extract_distance(universe, "resid 85-96 and name CA", "resid 137-139 150-152 and name C4'",    #Example MDAnalysis-style selections
                      use_center_of_mass=True)
                  
correlations = RegressionAnalyzer(result, target_values=cv).calc_linear_correlation() #CV array must have same number of indices as frames
plot_contact_correlations(result, correlations, top_n=20, cv_label="CV", color_by="interaction",
                          sort_by='r', output_path="plots/contact_CV_correlations.png")
```

## Documentation

The full guide, concepts, and API reference are at
<https://kamerlinlab.github.io/KINSHIP/>. To read them locally:

```bash
pip install mkdocs mkdocs-material "mkdocstrings[python]" "pymdown-extensions<10.16"
mkdocs serve        # http://127.0.0.1:8000
```

## Citation

If you use KINSHIP, please cite the papers for the analyses you use.

**KINSHIP**
> Brownless, A-L. R., Yehorova, D., Raj, S. A., Pinto, R., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks for Structural and Hydration Influences in Proteins (KINSHIP): A Unified Graph-Theory Analysis Framework" 

**KIN**

> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks: Identifying Evolutionarily Conserved Non-Covalent Interaction Networks Across Protein Families."

**KIF**

> Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes."

**WatCon**

> Brownless, A-L. R., Harrison-Rawn, T., & Kamerlin, S. C. L. "WatCon: A Python Tool for Analysis of Conserved Water Networks Across Protein Families." <https://doi.org/10.1021/jacsau.5c00447>

The methods behind PPN are cited on its
[documentation page](https://kamerlinlab.github.io/KINSHIP/user-guide/protein-path/).

## License and Disclaimer

KINSHIP is released under the [GNU General Public License v3.0](LICENSE).

As this software was made in part by people employed by Georgia Tech University we must also clarify: “The software is provided “as is.” Neither the Georgia Institute of Technology nor any of its units or its employees, nor the software developers of KINSHIP or any other person affiliated with the creation, implementation, and upkeep of the software’s code base, knowledge base, and servers (collectively, the “Entities”) shall be held liable for your use of the platform or any data that you enter. The Entities do not warrant or make any representations of any kind or nature with respect to the System, and the Entities do not assume or have any responsibility or liability for any claims, damages, or losses resulting from your use of the platform. None of the Entities shall have any liability to you for use charges related to any device that you use to access the platform or use and receive the platform, including, without limitation, charges for Internet data packages and Personal Computers. THE ENTITIES DISCLAIM ALL WARRANTIES WITH REGARD TO THE SERVICE,INCLUDING WARRANTIES OF MERCHANTABILITY, NON-INFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE TO THE FULLEST EXTENT ALLOWED BY LAW.”