# PTP phosphatase analysis

A complete workflow on three protein tyrosine phosphatases (PTPs), each with
phosphotyrosine (`PTR`) bound in the active site:

- **SsoPTP**, from *Sulfolobus solfataricus*
- **TkPTP**, from *Thermococcus kodakarensis*
- **VHZ**, human VH1-related phosphatase

The steps are: contacts in each structure, protein–ligand interaction energies
with AP-Net, contacts conserved across the three, and PyMOL scripts. The
structures are prepared as in [Preparing your system](../getting-started/preparing-inputs.md):
hydrogens added with one tool, chain A for the protein.

!!! warning "PTR is a protein residue name"
    KINSHIP registers `PTR` as phosphotyrosine, a protein residue (like `SEP`
    and `TPO`). A free `PTR` ligand is therefore analyzed as part of the
    protein: its contacts are found without `ligands=`, its endpoints have kind
    `protein`, and it is read into the chain's sequence when aligning. To treat
    it as a ligand, give it a residue name KINSHIP does not know (for example
    `PTL`) and name that in `ligands=`.

## Setup

```python
from pathlib import Path
import pandas as pd

from kinship import ContactAnalyzer, InteractionType, KINNetwork
from kinship.ligand import LigandInteractionAnalyzer

Path("ptp").mkdir(exist_ok=True)
structures = {
    "SsoPTP": "SsoPTP_PTR.pdb",
    "TkPTP": "TkPTP_PTR.pdb",
    "VHZ": "VHZ_PTR.pdb",
}
specific_types = [
    InteractionType.SALT_BRIDGE,
    InteractionType.HBOND,
    InteractionType.HYDROPHOBIC,
    InteractionType.PI_PI,
    InteractionType.CATION_PI,
]
```

Leaving `InteractionType.VDW` out of `specific_types` keeps only the specific
contact types.

## Step 1: contacts in each structure

```python
analyzer = ContactAnalyzer(scoring="binary", interaction_types=specific_types)

results = {}
for name, pdb in structures.items():
    result = analyzer.analyze(pdb)
    results[name] = result
    counts = result.to_dataframe()["interaction_type"].value_counts()
    print(f"{name}: {result.n_interactions} contacts")
    print(counts.to_string())
```

A structure with far fewer hydrogen bonds than the others usually lacks
hydrogens on part of the chain, or was protonated with a different tool.

## Step 2: protein–ligand energies with AP-Net

```python
ligand_analyzer = LigandInteractionAnalyzer()   # loads the AP-Net models

ligand_results = {}
for name, pdb in structures.items():
    energies = ligand_analyzer.analyze_pdb(pdb, ligand_resname="PTR", protein_chain="A")
    ligand_results[name] = energies
    print(f"\n{name}: total {energies.total_energy:.2f} kcal/mol")
    for contact in energies.get_top_interactions(n=5):
        print(f"  {contact.residue_id}: {contact.total_energy:.2f} kcal/mol "
              f"(elst {contact.elst:.2f}, disp {contact.disp:.2f})")
```

`get_top_interactions` sorts by total energy, most attractive first. AP-Net
models H, C, N, O, F, and S only, so the phosphorus of PTR is left out of the
energies, with a warning. See [Ligands](../user-guide/ligands.md).

## Step 3: conserved contacts

```python
kin = KINNetwork.from_structures(
    list(structures.values()),
    names=list(structures),
    chain="A",
    contact_analyzer_config={"scoring": "binary", "interaction_types": specific_types},
)
print(kin.summary(min_structures=2))
print(kin.metadata["alignment_method"])     # MUSCLE, for three structures

conserved = kin.find_conserved_interactions(1.0, structure="SsoPTP")   # in all three, SsoPTP numbering
for contact in kin.shared_contacts(min_structures=3)[:5]:
    print(f"MSA({contact.msa_pos1}, {contact.msa_pos2}) {contact.get_dominant_type()}: "
          f"{contact.pdb_positions}")
```

`pdb_positions` gives each structure's residue numbers for the same two
alignment columns, so the conserved contacts can be located in every
structure.

## Step 4: PyMOL scripts

```python
kin.visualize("ptp/SsoPTP_conserved.pml", structure="SsoPTP", min_conservation=1.0)
ligand_results["SsoPTP"].visualize("ptp/SsoPTP.pml")
```

The first call writes the conserved contacts as dashes and the residues as
spheres; the second writes one script per SAPT0 component that colors residues
and ligand atoms by energy. Both go into `ptp/visualization/`:

```text
load SsoPTP_PTR.pdb
@ptp/visualization/SsoPTP_conserved_kin_conservation_interactions.pml
@ptp/visualization/SsoPTP_sapt_elst.pml
```

See [Visualization](../user-guide/visualization.md) for the files each call
writes.

## Step 5: save the tables

```python
tables = []
for name, result in results.items():
    table = result.to_dataframe()
    table["structure"] = name
    tables.append(table)
pd.concat(tables, ignore_index=True).to_csv("ptp/ptp_contacts.csv", index=False)

kin.to_dataframe(min_structures=2).to_csv("ptp/ptp_shared_contacts.csv", index=False)
kin.compare().to_csv("ptp/ptp_compare.csv", index=False)
```

`kin.compare()` gives one row per aligned contact with its type and occupancy
in each structure. See [Shared networks](../user-guide/kin.md).
