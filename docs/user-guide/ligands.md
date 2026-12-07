# Ligands

KINSHIP finds protein–ligand contacts in two ways. Geometric contacts
(hydrogen bonds, salt bridges, metal coordination, halogen bonds, π stacking,
van der Waals, and so on) are found
by every analysis for each ligand you name with `ligands=`. AP-Net SAPT0
interaction energies, split into electrostatics, exchange, induction, and
dispersion, are computed only when you call `LigandInteractionAnalyzer`, and
can then be merged into a geometric result.

| | Geometric (`ContactAnalyzer` and the networks) | AP-Net (`LigandInteractionAnalyzer`) |
|---|---|---|
| Measures | Hydrogen bonds, salt bridges, metal coordination, halogen bonds, hydrophobic, π–π, cation–π, and van der Waals contacts | SAPT0 interaction energy per residue (kcal/mol) |
| Ligand partners | Protein, nucleic acid, other named ligands, waters, water sites | Protein residues only |
| Elements | Any | H, C, N, O, F, and S only |
| When it runs | Whenever the ligand is named in `ligands=` | Only when you call it |

AP-Net is never run for you: a ligand with elements it cannot model would
silently lose those atoms from every energy.

## Geometric ligand contacts

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="binary")
result = analyzer.analyze("complex.pdb", ligands=["ATP", "MG"])

ligand_contacts = [
    interaction for interaction in result.interactions
    if "ligand" in (interaction.endpoint1.kind.value, interaction.endpoint2.kind.value)
]
for interaction in ligand_contacts[:5]:
    print(interaction.to_string(), f"{interaction.distance:.2f} Å")
```

Ligands are never detected automatically, so a structure with several
ligands, cofactors, or crystallization additives never includes one by
accident. `ligands=` takes residue names, an MDAnalysis selection for one copy,
or a dict that gives different ligands one label; see
[Ligands in Preparing your system](../getting-started/preparing-inputs.md#ligands)
for the three forms.

### Ligand atom roles

Each ligand's atom roles come from its bonds (from the topology, or guessed
from distances) and its explicit hydrogens:

| Role | Atoms |
|---|---|
| Donor | N, O, or S with a hydrogen |
| Acceptor | Any O; N without a hydrogen and with fewer than three neighbors |
| Positive | Ammonium N (four neighbors); amidinium, guanidinium, and imidazolium N |
| Negative | Carboxylate, phosphate, sulfonate, and sulfate oxygens without a hydrogen |
| Aromatic | Planar 5- and 6-membered rings of sp2 atoms |
| Hydrophobic | Carbons bonded only to carbon and hydrogen; Cl, Br, and I |
| Halogen-bond donor | Cl, Br, or I bonded to one carbon (not F) |
| Metal | Atoms of metal elements, such as a named Mg²⁺, Zn²⁺, or Ca²⁺ ion, or the iron of a heme |

Every detector, in both the detailed and fast trajectory paths, uses these
roles. A warning appears when a ligand:

- has no hydrogens (its donors and charged groups cannot be found),
- has topology charges whose sum disagrees with its charged groups (salt
  bridges use the atom roles),
- has an unbonded atom named like a metal (`CO`, `NI`, `CU`) that the topology
  gives no element, so it is read as carbon or nitrogen (see below).

Pyridinium-type cations are not identified.

### Halogen bonds and metal coordination

A ligand's Cl, Br, or I forms a halogen bond (`halogenbond`) with an O, S, or
N lone pair on a protein, nucleic-acid, or other ligand residue. A ligand's
metal atom coordinates (`metal`) an O, S, or N lone pair on any residue,
waters included. A lone-pair N has no hydrogen, so a protonated lysine or
histidine nitrogen never coordinates. The criteria are those of PLIP; see
[Interaction types](../concepts/interaction-types.md).

A metal ion must be named like any other ligand:

```python
result = analyzer.analyze("complex.pdb", ligands=["GTP", "MG"], include_waters=True)
for interaction in result.interactions:
    if interaction.interaction_type.value == "metal":
        print(interaction.to_string(), f"{interaction.distance:.2f} Å", interaction.metadata)
```

Each contact's `metadata` names the atoms: `metal` and `partner` for
coordination, and `halogen`, `acceptor`, `donor_angle`, and `acceptor_angle`
for a halogen bond. The fast trajectory path does not fill in `metadata`.

#### Metals and element symbols

Any metal element is recognized when the topology gives elements: a PDB with
an element column, prmtop, tpr, or mol2. A psf, gro, or pqr has no elements,
so they are read from atom names:

- A single-atom ion is its name without charge or digits (`MG2+`, `ZN2`,
  `FE2`, `Na+`, `K+`) or a CHARMM ion name (`SOD`, `POT`, `CAL`, `CES`,
  `LIT`, `RUB`, `BAR`, `CAD`).
- In a larger ligand, a name starting with a metal symbol is that metal only
  when no organic element shares its first letter. A heme's `FE` and a
  zinc complex's `ZN` are metals, while `CO`, `CA`, `CD`, `NA`, `NI`, `CU`,
  and `HG` are read as carbon, nitrogen, or hydrogen, since a ligand's
  carbons, nitrogens, and hydrogens use those names too (a heme's pyrrole
  nitrogen is `NA`). A warning appears for such an atom when no other atom
  of the ligand is within bonding distance, as for the cobalt of a
  cobalamin; load a topology with elements to analyze it.

### Ligand endpoints

A ligand endpoint has kind `ligand`, part `whole`, and the ligand's own
residue name, number, and chain. With the dict form of `ligands=`, the label
is in `endpoint.attributes["ligand_label"]`.

```python
for interaction in ligand_contacts[:3]:
    ligand = interaction.endpoint1 if interaction.endpoint1.kind.value == "ligand" else interaction.endpoint2
    print(ligand.node_id(), ligand.part, ligand.attributes.get("ligand_label"))
```

### With and without ligands

`without_ligands()` returns a copy without the contacts that involve a named
ligand, so one analysis can be compared with and without its ligands. Score
columns and score channels follow their contacts.

```python
protein_only = result.without_ligands()
print(result.n_interactions, protein_only.n_interactions)
```

`KINNetwork`, `KIFNetwork`, and `WatConNetwork` have `without_ligands()` too.
A network copy shares the original's alignment, target values, and water
coordinates; values computed from the old results (KIF importance scores,
WatCon summaries) are cleared and recomputed on request.

### Ligands in the networks

`KINNetwork`, `KIFNetwork`, and `WatConNetwork` pass `ligands=` through to the
analysis in `add_structure`, `add_trajectory`, and `from_structures`.

**KIN.** After `align()`, protein and nucleic-acid residues are matched by MSA
column. A ligand is not in the alignment, so it is matched by its label (from
the dict form) or its residue name: `msa_pos` is `("ligand", "LIG")` on that
side. The same ligand contact is then conserved across structures even when
the ligand's residue number differs, and a ligand number is never read as a
protein residue.

```python
from kinship.kin import KINNetwork

kin = KINNetwork.from_structures(
    ["complex_a.pdb", "complex_b.pdb"],
    ligands={"ATP": "NUC", "ANP": "NUC"},
)
shared = kin.to_dataframe()
print(shared[shared["msa_pos2"].astype(str).str.contains("ligand")].head())
```

`find_conserved_interactions(structure=...)` projects a ligand contact onto
that structure's ligand. Copies of a ligand in different chains, such as one
ATP in each chain of a dimer, stay apart. The copy in the structure's main
chain (the chain with the most contacts), or the only copy, is
`("ligand", "LIG")`, so it matches across structures even when their chain
letters differ. Every other copy is `("ligand", "LIG", chain)` and matches the
copy in the same chain of another structure. Two copies in the same chain
share one position.

**WatCon.** `WatConNetwork` keeps water–ligand edges and counts them separately
from water–macromolecule edges (`water-ligand` in its summary). To follow the
waters around a ligand, center the analysis on it with `active_region`; see
[Ligands and waters](watcon.md#ligands-and-waters).

**Protein paths.** `ProteinPathNetwork` adds each named ligand as a connecting
node: paths can pass through it and it can be a sink, but it is never ranked.
See [Ligand nodes](protein-path.md#ligand-nodes).

### Nucleic acids

DNA and RNA are always analyzed, with roles from
`kinship/chemistry/registry.py`, so protein–DNA/RNA contacts include hydrogen
bonds, phosphate salt bridges, and π stacking with bases. Their parts are
phosphate backbone (`bb`), sugar (`su`), and base (`bs`). A named ligand
stacked on a base, such as an intercalator, gives π–π or cation–π contacts, as
with a protein ring.

### Fast trajectory path and PyMOL

The fast trajectory path identifies residues by number, so a named ligand must
not share a residue number with a protein or nucleic-acid residue, or with
another named ligand (one ATP 401 in each chain of a dimer). The analysis
stops with an error when they do; renumber the ligands or use `fast=False`.

PyMOL scripts select a ligand by residue number, name, and chain, so copies in
different chains are drawn separately, and ligand dashes end at the ligand's
heavy-atom center. When KINSHIP assigned missing chains, load the
`_prepped.pdb` or `_prepped.pqr` file it wrote
(`result.metadata["prepped_pdb"]`) in PyMOL, since the original file has no
chains to match.

## AP-Net SAPT0 energies

`LigandInteractionAnalyzer` uses AP-Net to split each protein–ligand contact
into SAPT0 energy components in kcal/mol. It needs TensorFlow and the AP-Net
models in `AP-Net/models`; see [Installation](../getting-started/installation.md).

| Component | Meaning |
|---|---|
| Electrostatics (`elst`) | Coulomb interaction between the charge distributions |
| Exchange (`exch`) | Pauli repulsion from electron overlap; always positive |
| Induction (`ind`) | Polarization and charge transfer |
| Dispersion (`disp`) | London dispersion (van der Waals attraction) |

### Single structure

```python
from kinship.ligand import LigandInteractionAnalyzer

ligand_analyzer = LigandInteractionAnalyzer()     # loads the AP-Net models
energies = ligand_analyzer.analyze_pdb("complex.pdb", ligand_resname="ATP")
print(energies.summary())

for contact in energies.get_top_interactions(n=10):
    print(f"{contact.residue_id}: {contact.total_energy:.2f} kcal/mol "
          f"(elst {contact.elst:.2f}, disp {contact.disp:.2f})")
```

| `LigandInteractionAnalyzer(...)` | Default | Meaning |
|---|---|---|
| `apnet_model_dir` | `AP-Net/models` next to the package | Where the AP-Net models are |
| `distance_cutoff` | 8.0 | Largest atom-pair distance (Å) given to AP-Net |
| `energy_threshold` | -0.1 | Residues with a total energy above this (kcal/mol) are not reported |
| `classifier` | `InteractionClassifier(energy_threshold, distance_cutoff)` | Assigns an interaction type to each residue |
| `water_names` | KINSHIP's water names | Residues treated as water and left out |

| `analyze_pdb(...)` | Default | Meaning |
|---|---|---|
| `ligand_resname` | required | Ligand residue name |
| `ligand_resid` | None | Which copy to analyze; every residue with the name is one ligand if None |
| `protein_chain` | None | Restrict the protein to one chain |
| `binding_site_radius` | 10.0 | Protein atoms within this distance (Å) of the ligand are included |
| `ligand_name`, `protein_name` | residue name, file name | Names used in the summary |
| `keep_atom_pairs` | False | Keep atom-pair energies in `atom_pair_energies` |

If the PDB has no chain IDs, they are assigned as in `ContactAnalyzer` and
WatCon, the labelled copy is written to `<pdb>_prepped.pdb`, and that file is
analyzed (`energies.metadata["prepped_pdb"]`). Residue IDs then match the
geometric analysis.

### Trajectory

```python
energies_md = ligand_analyzer.analyze_trajectory(
    "complex.prmtop", "complex.xtc",
    ligand_resname="LIG",
    ligand_resid=301,              # which copy, when there is more than one
    stride=50,                     # frames 0, 50, 100, ...
    snapshot_dir="snapshots_301",  # keep the frame PDBs (temporary if None)
)
print(energies_md.summary())
energies_md.frame_energies.to_csv("LIG_301_frames.csv", index=False)
```

Each sampled frame is written to a PDB of the whole structure without waters,
and `analyze_pdb` analyzes the `ligand_resid` copy, one frame after another.
Other copies of the ligand stay in the file and are listed as not protein.
`ligand_resid` is required when the topology has more than one copy. A list of
trajectory files is read back to back, with frame numbers running across all
of them. The result holds means over the analyzed frames:

- A residue or ligand atom with no contact in a frame counts as 0 in that
  frame's mean.
- `occupancy` on each contact is the fraction of frames with it. Its type and
  contact atoms are the most common over those frames.
- `frame_energies` has one row per frame and residue, zeros included, for
  spreads and time series.
- `summary()`, `visualize()`, and `to_contact_result()` work on the means.

Each frame runs the full AP-Net ensemble (seconds per frame), so time one
frame before choosing a stride. When the topology has no chain IDs (a prmtop,
for example), they are assigned as above and frame 0 is written to
`<topology>_prepped.pdb`; the snapshots carry the same chains.

### PyMOL scripts

```python
scripts = energies.visualize("results/site.pml")
# results/visualization/site_sapt_{elst,exch,ind,disp,total}.pml
```

Each script colors residues and ligand atoms by one SAPT0 component: red is
attractive (−5 kcal/mol), gray is 0, and blue is repulsive (+5 kcal/mol). The
view zooms to the ligand and shows residues within 5 Å as sticks. Load the
analyzed structure in PyMOL (a snapshot PDB for a trajectory, or the
`_prepped.pdb` file when chains were assigned), then run one script, for
example `@results/visualization/site_sapt_elst.pml`. `scale=`, `components=`,
and `nearby=` change the color range, the scripts written, and the stick
radius. When several ligand copies were analyzed together, pass
`ligand_resnum=`.

### What is included

- Only protein residues are paired with the ligand: names in
  `kinship.chemistry.PROTEIN_RESIDUE_NAMES`, or any residue with N, CA, and C
  backbone atoms (modified amino acids such as MSE). ATOM and HETATM records
  do not matter. Ions, cofactors, other ligand copies, and waters within
  `binding_site_radius` are left out and listed in
  `metadata["excluded_residues"]` and in `summary()`. For waters around a
  ligand, use [WatCon](watcon.md).
- AP-Net models H, C, N, O, F, and S only. Atoms of any other element (P, Cl,
  Br, I, metals) or with a blank element column are left out of every energy.
  An `APNetIgnoredAtomsWarning` lists them, and `summary()` repeats the list
  (`metadata["ignored_ligand_atoms"]` and `["ignored_protein_atoms"]`).
- The structure must contain hydrogens, and the ligand needs the right
  protonation state; see [Preparing your system](../getting-started/preparing-inputs.md).

!!! warning "Phosphates and metals"
    A nucleotide's phosphorus atoms and a bound metal ion are left out of
    every AP-Net energy. Energies with the phosphate tail of ATP or GTP miss
    those atoms; read them alongside the geometric contacts.

### Interaction types

Each residue gets one interaction type from its summed SAPT0 components and
the most common element on each side of its atom pairs:

1. Electrostatics below `elst_threshold` (−2.0 kcal/mol) with N or O: a
   hydrogen bond when a hydrogen is involved, otherwise a salt bridge.
2. Electrostatics plus induction below `hbond_threshold` (−1.5 kcal/mol) with
   a hydrogen and an N, O, or F acceptor: a hydrogen bond.
3. Dispersion-dominated, below `disp_threshold` (−0.5 kcal/mol), carbon on
   both sides: hydrophobic.
4. Any other attractive residue: vdW.

A hydrogen bond with no N, O, F, or S heavy atom pair is relabelled vdW. These
types are a rough guide: π–π and cation–π are never assigned, and "salt
bridge" means strong electrostatics with N or O, not two charged groups. Use
the geometric contacts for interaction types. The thresholds are set on the
classifier:

```python
from kinship.ligand import InteractionClassifier

classifier = InteractionClassifier(
    elst_threshold=-2.0,
    disp_threshold=-0.5,
    hbond_threshold=-1.5,
    energy_threshold=-0.1,
    distance_cutoff=5.0,
)
custom_analyzer = LigandInteractionAnalyzer(classifier=classifier)
```

### Working with the result

```python
print(f"Total: {energies.total_energy:.2f} kcal/mol")
print(f"elst {energies.total_elst:.2f}, exch {energies.total_exch:.2f}, "
      f"ind {energies.total_ind:.2f}, disp {energies.total_disp:.2f}")

from kinship import InteractionType

hbonds = energies.get_interactions_by_type(InteractionType.HBOND)
strongest_elst = energies.get_top_interactions(n=5, by="elst")
close = [ri for ri in energies.residue_interactions if ri.distance <= 4.0]

for ri in energies.residue_interactions[:5]:
    print(ri.residue_id, ri.interaction_type.to_string(), f"{ri.total_energy:.2f}",
          ri.ligand_atom, ri.protein_atom, ri.n_atom_pairs)
```

`LigandInteractionResult`:

| Attribute or method | Meaning |
|---|---|
| `residue_interactions` | One `ResidueInteraction` per protein residue, most attractive first |
| `total_elst`, `total_exch`, `total_ind`, `total_disp`, `total_energy` | Sums over every atom pair (kcal/mol) |
| `residue_energies`, `ligand_atom_energies` | SAPT0 terms per residue and per ligand heavy atom, without the energy threshold (used for coloring) |
| `frame_energies` | Trajectory only: one row per frame and residue |
| `atom_pair_energies` | Atom-pair energies, with `keep_atom_pairs=True` |
| `metadata` | Paths, ligand residue IDs, ignored atoms, excluded residues, frame count |
| `get_top_interactions(n, by)` | The `n` lowest values of `by` (default `total_energy`) |
| `get_interactions_by_type(type)` | Residues of one `InteractionType` |
| `summary()`, `visualize()`, `to_contact_result()` | Text report, PyMOL scripts, conversion (below) |

Each `ResidueInteraction` has `residue_id` (`NAME-NUM-CHAIN`),
`interaction_type`, `total_energy`, `elst`, `exch`, `ind`, `disp`,
`n_atom_pairs`, `distance` (closest atom pair, Å), `ligand_atom` and
`protein_atom` (the heavy atoms of the contact), and `occupancy` (1 for a
single structure).

As a guide, a residue total below −0.5 kcal/mol is a significant contact,
below −2 kcal/mol a strong one, and below −5 kcal/mol a dominant one.
`dominant_component()` on `SAPTComponents` names the largest attractive term.

To compare binding sites across complexes, analyze each and compare the
residue sets:

```python
results = {
    name: ligand_analyzer.analyze_pdb(name, ligand_resname="ATP", binding_site_radius=6.0)
    for name in ["complex_a.pdb", "complex_b.pdb"]
}
sites = {
    name: {ri.residue_id for ri in res.residue_interactions if ri.total_energy < -0.5}
    for name, res in results.items()
}
print(sorted(set.intersection(*sites.values())))
```

The residue IDs include chain and number, so compare structures with the same
numbering, or map them through a [KIN alignment](kin.md) first.

## Merging geometric and AP-Net contacts

`to_contact_result()` turns AP-Net energies into a `ContactResult`, so they can
be used in KIN, KIF, classification, regression, and network operations.
Merge it into a geometric result:

```python
contacts = energies.to_contact_result(min_energy=-0.5)
geometric = analyzer.analyze("complex.pdb", ligands=["ATP"])
merged = geometric.merge(contacts)

print(merged.get_score_channel("sapt_energy"))     # kcal/mol; NaN for non-AP-Net contacts
print(contacts.interactions[0].metadata["elst"])    # components of the (mean) energy
```

`to_contact_result(min_energy=-0.5, ligand_residue=None)`:

- uses the analyzed ligand residue (`NAME-NUM-CHAIN`) as the ligand endpoint,
  kind `ligand` and part `whole`, so it is the same node as in the geometric
  analysis. When several copies were analyzed together, pass
  `ligand_residue="LIG-301-A"`.
- keeps contacts at or below `min_energy` (kcal/mol); for a trajectory, the
  mean energy is filtered.
- labels the protein endpoint `mc` when the closest protein atom is in the
  backbone and `sc` otherwise. The contact atoms are in
  `metadata["ligand_atoms"]` and `metadata["protein_atom"]`, not in the
  contact identity, so the same residue contact made through different atoms
  in two structures is one contact.
- scores a trajectory by presence: 1 in frames where the energy is at or below
  `min_energy`, so ligand contacts vary across frames in KIF. A single
  structure has no score table.
- puts the SAPT0 total energies in the `"sapt_energy"` score channel (frames ×
  contacts).

`ContactResult.merge(other, name="merged")`, with an AP-Net result on either
side:

- AP-Net contacts replace the geometric contacts between that ligand and its
  non-water partners.
- Ligand–water and water-site contacts are kept and attached to the same
  ligand node.
- Geometric contacts keep their scores (for example sigmoid occupancy);
  AP-Net contacts are presence per frame. A single-structure result merged
  into a trajectory counts as present on every frame.
- The `"sapt_energy"` channel has the AP-Net energies and NaN for every other
  contact.

In PyMOL, the AP-Net dashes of a merged result can be colored by one SAPT0
component on the same red–gray–blue scale; other contacts keep their type
color:

```python
from kinship.visualization import write_dual_pymol

write_dual_pymol("results/merged.pml", interactions=merged.interactions, ligand_color_by="elst")
```

A network's `visualize()` takes `ligand_color_by=` too.

## AP-Net or WatCon for a binding site

Both `LigandInteractionAnalyzer` and `WatConNetwork` with `ligands=` can
analyze a protein–ligand complex, but they measure different things and are
run separately.

| | `LigandInteractionAnalyzer` | `WatConNetwork` with a ligand |
|---|---|---|
| Measures | SAPT0 interaction energy (kcal/mol) from AP-Net | Geometric contacts (hydrogen bonds, van der Waals, ...) |
| Partners of the ligand | Protein residues only | Waters and water sites, plus protein and nucleic-acid residues |
| Waters | Left out | The main subject |
| Trajectory score | Mean energy over sampled frames, absent = 0 | Occupancy: fraction of frames with the contact |
| Speed | AP-Net on each sampled frame (seconds per frame) | Every frame, fast |
| PyMOL output | `result.visualize()`: structure colored by energy | `watcon.visualize()`: contact dashes and site spheres |

For a full picture of a binding site, run both: AP-Net energies for the direct
protein contacts, and WatCon centered on the ligand
(`active_region="resname LIG"`) for the water network around it. See
[Ligands and waters](watcon.md#ligands-and-waters) for that setup.

## See also

- [Protein paths](protein-path.md#ligand-nodes): ligands as path nodes
- [Visualization](visualization.md#sapt0-energies): SAPT0 coloring of structures and dashes
- [PTP example](../examples/ptp-analysis.md): a full ligand workflow
- [API reference](../api/ligand.md)
