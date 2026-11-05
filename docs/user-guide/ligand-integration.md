# Protein-Ligand Complex Analysis

KINSHIP finds protein–ligand contacts in two ways:

| | Geometric (`ContactAnalyzer`) | AP-Net (`LigandInteractionAnalyzer`) |
|---|---|---|
| What it measures | Hydrogen bonds, salt bridges, hydrophobic, π–π, cation–π, and van der Waals contacts | SAPT0 interaction energy per residue (kcal/mol) |
| Ligand partners | Protein, nucleic acid, waters, water sites | Protein residues |
| Elements | Any | H, C, N, O, F, S only |
| When it runs | Whenever the ligand is named in `ligands=` | Only when you call it |

AP-Net is never run for you: a ligand with elements it cannot model would
silently lose those atoms from every energy. Call `LigandInteractionAnalyzer`
yourself when you want energies, and merge them in as below.

## Geometric ligand contacts

Name each ligand. Ligands are never detected automatically, so a structure
with several ligands, cofactors, or crystallization additives never includes
one by accident.

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("complex.pdb", ligands=["LIG"])
```

Ligand endpoints have kind `ligand`, part `whole`, and the ligand's own
residue name, number, and chain. The ligand's atom roles (donors, acceptors,
charged groups, aromatic rings, hydrophobic atoms) come from its bonds and
hydrogens; see the README section on ligands for the rules and warnings.

The networks pass `ligands=` through:

```python
from kinship.kin import KINNetwork
from kinship.kif import KIFNetwork
from kinship.watcon import WatConNetwork

kin = KINNetwork.from_structures(["bound1.pdb", "bound2.pdb"], ligands=["LIG"])
kif = KIFNetwork()
kif.add_trajectory("system.prmtop", "traj.dcd", target_values=rmsd, ligands=["LIG"])
watcon = WatConNetwork()
watcon.add_structure("site", topology="complex.pdb", ligands=["LIG"])
```

### Comparing different ligands

Give ligands a shared label to compare them across structures:

```python
result = analyzer.analyze("complex_atp.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})
```

The label is kept in `endpoint.attributes["ligand_label"]`.

## AP-Net energies

```python
from kinship.ligand import LigandInteractionAnalyzer

energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="LIG")
print(energies.summary())
contacts = energies.to_contact_result(min_energy=-0.5)
```

`to_contact_result()`:

- uses the analyzed ligand residue (`NAME-NUM-CHAIN`) as the ligand endpoint,
  so it is the same node as the geometric analysis. When several copies were
  analyzed together, pass `ligand_residue="LIG-301-A"`.
- keeps contacts at or below `min_energy` (kcal/mol).
- labels the protein endpoint `mc` when the closest protein atom is in the
  backbone and `sc` otherwise. The contact atoms are in
  `metadata["ligand_atoms"]` and `metadata["protein_atom"]`, not in the contact
  identity, so the same residue contact made through different atoms in two
  structures is one contact.
- scores a trajectory by presence: 1 in frames where the energy is at or below
  `min_energy`. A single structure has no score table.
- puts the SAPT0 total energies in the `"sapt_energy"` score channel:

```python
contacts.get_score_channel("sapt_energy")   # frames x contacts, kcal/mol
contacts.interactions[0].metadata["elst"]   # components of the mean energy
```

## Merging geometric and AP-Net contacts

```python
geometric = analyzer.analyze("complex.pdb", ligands=["LIG"])
merged = geometric.merge(contacts)
```

- AP-Net contacts replace the geometric contacts between that ligand and its
  non-water partners.
- Ligand–water and water-site contacts are kept and attached to the same
  ligand node.
- Scores: geometric contacts keep their scores (for example sigmoid
  occupancy); AP-Net contacts are presence per frame. A single-structure
  result merged into a trajectory counts as present on every frame.
- The `"sapt_energy"` channel has the AP-Net energies and NaN for every other
  contact.

The merged result works with KIN, KIF, classification, regression, and
network operations like any other `ContactResult`.

## With and without ligands

`without_ligands()` drops every contact that involves a named ligand. Score
columns and score channels follow their contacts.

```python
protein_only = merged.without_ligands()
kin_protein = kin.without_ligands()      # also KIFNetwork and WatConNetwork
```

A network copy shares the original's alignment, target values, and water
coordinates. Values computed from the old results (KIF importance scores,
WatCon summaries) are cleared and recomputed on request.

## Ligands in aligned KIN networks

After `align()`, protein and nucleic-acid residues are matched by MSA column.
A ligand is not in the alignment, so it is matched by its label (from the
`ligands={...}` dict) or its residue name: `msa_pos` is `("ligand", "LIG")` on
that side. The same ligand–residue contact is then conserved across structures
even when the ligand's residue number differs, and a ligand number is never
read as a protein residue. `find_conserved_interactions(structure=...)`
projects a ligand contact onto that structure's ligand at the same position.
In PyMOL, ligand dashes end at the ligand's heavy-atom center.

Copies of a ligand in different chains, such as one ATP in each chain of a
dimer, stay apart. The copy in the structure's main chain (the chain with the
most contacts), or the only copy, is `("ligand", "LIG")`, so it matches
across structures even when their chain letters differ. Every other copy is
`("ligand", "LIG", chain)` and matches the copy in the same chain of another
structure. Two copies in the same chain share one position.

## Ligands in protein path networks

`ProteinPathNetwork` leaves ligands out unless they are named. With
`ligands=`, each named ligand is a node joined by its contacts:

```python
from kinship.protein_path import ProteinPathNetwork

paths = ProteinPathNetwork.from_structure("complex.pdb", ligands=["GTP", "MG"])
profile = paths.communication_profile(sinks=["GTP"])
```

A ligand can carry a path from one residue to another and can be a sink or
seed (by node id, `"GTP-179-A"`, or residue name, `"GTP"`). Only protein
residues are ranked: ligand nodes are not sources, have no row in
`rank_nodes()` or `communication_profile()`, and have no sphere in the PyMOL
scripts. Path dashes end at the ligand's heavy-atom center. See
[Protein Path Network](protein-path-network.md#ligand-nodes).

## PyMOL and chains

Ligand dashes and centers select the ligand by residue number, name, and
chain, so copies in different chains are drawn separately. When chains were
missing and KINSHIP assigned them, load the prepped file it wrote
(`result.metadata["prepped_pdb"]`, a `_prepped.pdb` or `_prepped.pqr`) in
PyMOL, since the original file has no chains to match.

## Limitations

1. **AP-Net elements**: H, C, N, O, F, and S. Other atoms are left out of the
   energies with a warning. See [Ligand Analysis](ligand.md) for setup.
2. **Trajectory cost**: AP-Net runs once per analyzed frame; choose a stride
   that keeps the run time reasonable.
3. **Ligand–nucleobase stacking** is not detected yet; a warning appears when
   ligands and nucleic acids are analyzed together.
4. **Metal ions**: metal coordination is not detected. A named metal ion (or a
   ligand with a metal atom) has no atom role, so its contacts are labelled
   vdW, with a warning.
5. **Fast trajectory analysis** identifies residues by number, so named
   ligands must not share a number with a protein or nucleic-acid residue or
   with each other (one ATP 401 in each chain of a dimer). Renumber them or
   use `fast=False`.

## API Reference

### `LigandInteractionResult.to_contact_result()`

```python
def to_contact_result(
    self,
    min_energy: float = -0.5,
    ligand_residue: Optional[str] = None,
) -> ContactResult:
```

### `ContactResult.merge()`

```python
def merge(
    self,
    other: "ContactResult",
    name: str = "merged",
) -> "ContactResult":
```
