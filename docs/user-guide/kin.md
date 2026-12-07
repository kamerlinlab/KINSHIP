# Shared Networks (KIN)

`KINNetwork` finds the non-covalent contacts that a set of related structures
have in common, and the ones that differ between them. Use it for homologs,
point mutants, crystal forms, or simulations of the same protein in different
states. Contacts are detected in each structure, the sequences are aligned, and
a contact is matched across structures by the alignment columns of its two
residues, so structures with different residue numbering can be compared.

```python
from kinship.kin import KINNetwork

# Analyze each structure, then align their chain A sequences (MUSCLE for three or more)
kin = KINNetwork.from_structures(
    ["protein1.pdb", "protein2.pdb", "protein3.pdb"],
    chain="A",
)

# Contacts on the same alignment columns in at least two structures
shared = kin.shared_contacts(min_structures=2)

# Contacts in every structure, numbered for protein1
conserved = kin.find_conserved_interactions(1.0, structure="protein1")

# Contacts in at least 80% of structures, as PyMOL scripts on protein1
kin.visualize("conserved.pml", structure="protein1", min_conservation=0.8)

# Contacts of protein1 that protein2 lacks
only_in_1 = kin.subtract("protein1", "protein2")
only_in_1.visualize("only_in_protein1.pml")

print(kin.summary(min_structures=2))
```

Prepare every structure the same way before comparing them (hydrogens,
protonation, chain IDs, ligand names); see
[Preparing your system](../getting-started/preparing-inputs.md).

## Building the network

### From structure files

`KINNetwork.from_structures()` runs contact analysis on each file and then
aligns the structures.

```python
from kinship import InteractionType

kin = KINNetwork.from_structures(
    ["protein1.pdb", "protein2.pdb", "protein3.pdb"],
    names=["human", "mouse", "yeast"],
    chain="A",
    contact_analyzer_config={
        "scoring": "binary",
        "interaction_types": [
            InteractionType.SALT_BRIDGE,
            InteractionType.HBOND,
            InteractionType.HYDROPHOBIC,
            InteractionType.PI_PI,
            InteractionType.CATION_PI,
        ],
    },
)
print(kin.get_structure_ids())
```

It prints the number of contacts in each structure and the alignment length
as it goes.

| Argument | Default | Meaning |
|---|---|---|
| `topologies` | required | One structure or topology file per protein. Any format MDAnalysis reads (PDB, prmtop, psf, tpr, ...). |
| `names` | file stems | Structure IDs, one per file. |
| `chain` | `"A"` | Protein chain whose sequence is aligned. A file without that chain uses its first protein chain, with a warning. Nucleic acid is always aligned; see [Nucleic acids](#nucleic-acids). |
| `align` | `True` | Align after contact analysis. With `False` contacts are matched by identity (see [Networks without alignment](#networks-without-alignment)). |
| `aligner` | `"auto"` | `"auto"`, `"pairwise"`, `"muscle"`, or `"structure"`; see [Aligning](#aligning). |
| `muscle_exe` | `"muscle"` | MUSCLE executable name or path. |
| `name` | `"KINNetwork"` | Name of the network. |
| `contact_analyzer_config` | `None` | Keyword arguments for `ContactAnalyzer` (`scoring`, `interaction_types`, `min_sequence_separation`, ...). See [Contact analysis](contacts.md). |
| other keywords | | Passed to `ContactAnalyzer.analyze()` for every structure, for example `ligands=`, `include_waters=True`, `first_res=`, `last_res=`. |

Waters are left out of the contact analysis unless you pass
`include_waters=True`. `min_structures` is not set when the network is built;
it is an argument of `shared_contacts()`, `summary()`, `to_dataframe()`, and
`project_to_structure()`, and defaults to 2. `find_conserved_interactions()`
and `visualize()` take a fraction, `min_conservation`, which defaults to
`kin.conserved_threshold` (0.5).

#### Ligands

Pass `ligands=` to analyze ligand contacts in every structure. The ligand
selection forms are described in
[Preparing your system](../getting-started/preparing-inputs.md#ligands).

```python
kin_lig = KINNetwork.from_structures(
    ["complex_a.pdb", "complex_b.pdb"],
    chain="A",
    ligands=["ATP"],
)
ligand_contacts = [
    c for c in kin_lig.shared_contacts()
    if isinstance(c.msa_pos1, tuple) or isinstance(c.msa_pos2, tuple)
]
print(ligand_contacts[0].msa_pos2)   # ('ligand', 'ATP')
```

A ligand is not part of the alignment. It is matched across structures by its
label, so the same ligand contact is conserved whatever the ligand's residue
number. The label is the residue name, or the value given in
`ligands={"ATP": "NUC", "ANP": "NUC"}` when different ligands should be
compared as one. See [How contacts are matched](#how-contacts-are-matched).
`kin.without_ligands()` returns a copy of the network without ligand contacts,
so the same analysis can be compared with and without them; see
[Ligands](ligands.md).

### By hand

Add structures one at a time with `add_structure()`, then call `align()`.
`add_structure()` takes the same keyword arguments as
`ContactAnalyzer.analyze()`, including `trajectory=`.

```python
kin = KINNetwork("homologs")
kin.add_structure("protein1", topology="protein1.pdb")
kin.add_structure("protein2", topology="protein2.pdb")
kin.add_structure("protein3", topology="protein3.pdb")

kin.align(chain="A")   # three structures: MUSCLE
print(kin.metadata["alignment_method"])   # 'muscle'
```

To compare results you already have, such as two simulations analyzed with
`ContactAnalyzer` or a `WatConNetwork`, add them with `add_result()`. Each
result must come from a file MDAnalysis can read a sequence from.

```python
from kinship.contacts import ContactAnalyzer

analyzer = ContactAnalyzer()
state_a = analyzer.analyze("stateA.prmtop", "trajectory.dcd")
state_b = analyzer.analyze("stateB.prmtop", "trajectory.dcd")

states = KINNetwork("stateA_vs_stateB")
states.add_result("stateA", state_a)
states.add_result("stateB", state_b)
states.align(chain="A")   # two structures: pairwise
```

Adding a structure to an aligned network drops the alignment, with a warning,
until you call `align()` again. Contacts given directly with
`add_structure(id, interactions=[...])` have no structure file to read a
sequence from, so aligning them needs `msa=` and `residue_maps=`.

### Aligning

`align()` reads each structure's sequence and residue numbers with MDAnalysis
from the file its contacts came from, aligns the sequences, and from then on
matches contacts by alignment column. `aligner` picks the method:

| `aligner` | Two structures | Three or more |
|---|---|---|
| `"auto"` (default) | pairwise BLOSUM62 | MUSCLE |
| `"pairwise"` | pairwise BLOSUM62 | error |
| `"muscle"` | MUSCLE | MUSCLE |
| `"structure"` | CE structural alignment | CE structural alignment |

```python
kin.align(chain="A", aligner="muscle")      # MUSCLE for any number of structures
kin.align(chain="A", aligner="structure")   # by structure, for divergent sequences
print(kin.metadata["alignment_method"])     # 'structure'
```

- **Pairwise** is a global BLOSUM62 alignment with free end gaps, so a shorter
  protein aligned to a longer homolog leaves the extra residues as one
  overhang. MUSCLE penalises end gaps and can scatter the shorter protein's
  ends across the longer one's extra residues, which is why two structures
  default to the pairwise alignment.
- **MUSCLE** is looked up as `muscle_exe` as given, then on `PATH`, then in
  the folder of the running Python (a conda environment's `bin`, even when the
  environment is not activated). When it is needed and is missing or fails,
  `align()` raises an error; there is no fallback. Install it with
  `conda install bioconda::muscle`. A network that is never aligned does not
  need MUSCLE.
- **Structure** aligns each structure to the reference (the first structure,
  or `reference=`) with CE (Combinatorial Extension) on its CA atoms. Residues
  that superpose onto the same reference residue share a column. A residue
  that pairs with no reference residue gets a column of its own, so it is
  never counted as conserved. Use it when the sequences are too divergent for
  a sequence alignment to be trusted. Each structure needs at least 16
  residues with a CA atom.

`kin.metadata["alignment_method"]` records what was used: `"pairwise"`,
`"muscle"`, `"structure"`, or `"loaded"` for an alignment you supplied. With
nucleic acid the method of each block is listed, for example
`"pairwise; nucleic acid: pairwise"`. The alignment itself is
`kin.alignment.msa`.

#### Nucleic acids

DNA and RNA are aligned as their own block, after the protein's columns, so a
nucleotide never shares a column with an amino acid (their letters A, C, G, T
overlap). Each structure contributes every nucleic-acid chain, joined in file
order. Nucleotides are read under any registered name (`DA`, `DA5`, `A3`,
`RA`, `ADE`, ...) as their parent base, so a CHARMM and an AMBER copy of the
same duplex align.

- The nucleic-acid block is always aligned by sequence: pairwise with the
  NUC.4.4 matrix and free end gaps for two structures, MUSCLE for more. U
  scores as T, so DNA and RNA align.
- `aligner="structure"` applies CE to the protein block only; the nucleic-acid
  block is aligned by sequence. Structures without protein raise an error with
  `aligner="structure"`.
- A structure with no nucleic acid gets gaps in that block, so its protein
  contacts still match.
- Nucleic-acid-only structures align the same way, with only the one block.

#### A precomputed alignment

Pass `msa=` to use an alignment you already have, such as a curated family
alignment. Its sequence names must be the structure IDs, and each sequence must
match the residues read from that structure: the protein residues, then the
nucleic-acid residues.

```python
from kinship.alignment.msa import MSAAligner

kin.alignment.msa.save("family.fasta")   # FASTA; format="clustal" also works

msa = MSAAligner().load("family.fasta")  # loading needs no MUSCLE
kin.align(chain="A", msa=msa)
print(kin.metadata["alignment_method"])   # 'loaded'
```

#### Choosing the residues to align

`chain` picks the protein chain whose sequence is aligned; a file without
chain IDs uses every protein residue. Every nucleic-acid chain is aligned
regardless of `chain`. To align other residues, give `selections=` an
MDAnalysis selection per structure ID, or a list of selections joined in that
order (for example to put a dimer's ligand-bound subunit first). Selected
protein and nucleic-acid residues each go to their own block, in the order
selected. Structures not named in `selections` use `chain`.

```python
kin.align(selections={
    "protein1": "resid 1:120",
    "protein2": ["resid 1:60", "resid 61:120"],
    "protein3": "resid 1:120",
})
```

Residues are matched to columns by chain and number. A contact with a residue
in a chain that was not aligned is left out of the comparison, so in a dimer
aligned on chain A, chain B's contacts are not counted as chain A's. To compare
both chains, align both: `selections={"id": ["chainID A", "chainID B"]}` for
each structure. A topology without chain IDs is labelled the way contact
analysis labels it: the first residue with each number is chain A, the next B.

`residue_maps=` (sequence index to `(resname, residue number, chain)` per
structure) replaces the residue numbering read from the files, and
`reference=` sets the reference structure (default: the first added).

### Networks without alignment

Without `align()` (or with `from_structures(..., align=False)`), contacts match
only when both endpoints (residue name, number, chain, and part, such as main
chain or side chain) and the interaction type are identical. MUSCLE is not needed. Use this
for structures that already share one numbering, such as an ensemble or
replicas of one protein.

```python
ensemble = KINNetwork("ensemble")
ensemble.add_structure("frame1", topology="protein1.pdb")
ensemble.add_structure("frame2", topology="protein2.pdb")

conserved = ensemble.find_conserved_interactions(min_conservation=0.8)
print(conserved[0].metadata["structures"])
ensemble.visualize("ensemble_conserved.pml")
```

You can also add contacts you already have:

```python
from kinship import Endpoint, Interaction

def contact(name1, num1, name2, num2, kind, distance):
    return Interaction(
        Endpoint.from_residue(name1, num1, chain="A"),
        Endpoint.from_residue(name2, num2, chain="A"),
        kind,
        distance=distance,
    )

toy = KINNetwork("toy")
toy.add_structure("1ABC", [
    contact("SER", 20, "ASP", 25, InteractionType.HBOND, 2.9),
    contact("LYS", 40, "GLU", 45, InteractionType.SALT_BRIDGE, 3.5),
])
toy.add_structure("2DEF", [
    contact("SER", 20, "ASP", 25, InteractionType.HBOND, 3.0),
])
print(toy.find_missing_interactions("2DEF", min_conservation=0.5))   # the LYS40-GLU45 salt bridge
```

`find_conserved_interactions()`, `find_missing_interactions()`, the similarity
matrix, `analyze()`, and `visualize()` (without `structure=`) work without an
alignment. `shared_contacts()`, `summary()`, `compare()`, and `subtract()` need
one; `to_dataframe()` returns the per-interaction table instead of shared
contacts.

## How contacts are matched

- **Aligned.** A protein contact is the pair of alignment columns of its two
  residues, whatever the interaction type. A hydrogen bond in one structure and
  a van der Waals contact in another on the same columns are one shared
  contact; each structure's type is kept in `SharedContact.interaction_types`.
  Residues on a gap, or in a chain that was not aligned, have no column, and
  their contacts are left out.
- **Ligands** are matched by label (residue name, or the label from
  `ligands={...}`), so `msa_pos` is `("ligand", label)` on that side. Copies of
  one ligand in different chains are kept apart: a copy outside the
  structure's main chain is `("ligand", label, chain)`.
- **Waters** are left out of `shared_contacts()` and everything built on it.
  `subtract()` compares water sites by position (see below). For conserved
  water sites use [`WatConNetwork`](watcon.md).
- **Unaligned.** Contacts match by exact endpoint identity and type.

See [Conservation methods](../concepts/conservation.md) for how this
compares with identity and spatial-site conservation.

## Finding shared and conserved contacts

### Shared contacts

`shared_contacts(min_structures=2)` returns `SharedContact` objects in
alignment space, most conserved first.

```python
shared = kin.shared_contacts(min_structures=2)
for c in shared[:5]:
    print(c.msa_pos1, c.msa_pos2, f"{c.conservation_score:.0%}",
          c.get_dominant_type(), c.interaction_types)
```

| Attribute | Meaning |
|---|---|
| `msa_pos1`, `msa_pos2` | Alignment columns (1-based), or a ligand position `("ligand", label[, chain])`. |
| `structures` | Set of structure IDs with the contact. |
| `n_structures` | `len(structures)`. |
| `conservation_score` | Fraction of all structures with the contact. |
| `interaction_types` | Structure ID → interaction type there. |
| `pdb_positions` | Structure ID → `(res1, res2)` residue numbers there. |
| `pdb_chains`, `pdb_names` | Structure ID → chain IDs and residue names. |
| `occupancies` | Structure ID → fraction of frames (1 for a single structure). |
| `get_dominant_type()` | The most common type across structures. |

When several contacts in one structure share the same two columns (for example
a main-chain and a side-chain contact), the most frequent one gives the type,
residues, and occupancy.

### Contacts in one structure's numbering

`find_conserved_interactions(min_conservation, structure=...)` returns
`Interaction` objects numbered for one structure, with `occupancy` set to the
conservation fraction. A conserved contact that structure lacks is placed on
its residues at the same columns (`metadata["projected"]` is `True`), and
dropped when either column is a gap there. Without `structure=`, each contact
comes from the first structure that has it.

```python
conserved = kin.find_conserved_interactions(0.8, structure="protein1")
for interaction in conserved[:5]:
    meta = interaction.metadata
    print(interaction.to_string(), meta["msa_pos1"], meta["msa_pos2"],
          meta["structures"], meta["projected"])
```

`structure=` takes a structure ID or the path of the file it was analyzed from.

### Missing and unique contacts

`find_missing_interactions(target, min_conservation)` gives the conserved
contacts that the target lacks, numbered for the target. Contacts on a gap in
the target are left out.

```python
missing = kin.find_missing_interactions("protein3", min_conservation=0.6)
for interaction in missing[:5]:
    print(interaction.to_string(), "present in", ", ".join(interaction.metadata["structures"]))

# Contacts found in only one structure
all_contacts = kin.shared_contacts(min_structures=1)
for structure_id in kin.get_structure_ids():
    unique = [c for c in all_contacts if c.structures == {structure_id}]
    print(f"{structure_id}: {len(unique)} unique contacts")
```

The usual categories, and how to get them:

| Category | Contacts | How |
|---|---|---|
| Conserved | In every structure | `find_conserved_interactions(1.0, structure=...)` |
| Highly conserved | In at least 80% of structures | `find_conserved_interactions(0.8, structure=...)` |
| Shared | In at least N structures | `shared_contacts(min_structures=N)` |
| Unique | In one structure only | `shared_contacts(1)`, filter `c.structures == {id}` |
| Missing | Conserved elsewhere, absent from one structure | `find_missing_interactions(id, min_conservation)` |

### Conservation by interaction type

```python
from collections import Counter

by_type = Counter(
    c.get_dominant_type() for c in kin.shared_contacts() if c.conservation_score >= 0.8
)
print(by_type.most_common())
```

### Similarity between structures

`calculate_network_similarity(a, b)` is the Jaccard index of two structures'
contacts (alignment column pairs when aligned, full contact identities
otherwise). `get_similarity_matrix()` gives every pair as a DataFrame.

```python
print(kin.calculate_network_similarity("protein1", "protein2"))
print(kin.get_similarity_matrix().round(2))
```

### Summary, tables, and statistics

```python
print(kin.summary(min_structures=2))

df = kin.to_dataframe(min_structures=2)
df.to_csv("shared_contacts.csv", index=False)

# Shared contacts as dicts in one structure's numbering
for row in kin.project_to_structure("protein1", min_structures=2)[:3]:
    print(row)

stats = kin.analyze()
print(stats["num_structures"], stats["num_conserved"], stats["n_shared"])
```

`summary()` lists the structures and their contact counts, the number of shared
contacts, how many are in at least 80% and 50% of structures, and the ten most
conserved, labelled by alignment columns (`MSA(45, 120) - hbond (3/3
structures)`).

`to_dataframe()` columns:

| Column | Meaning |
|---|---|
| `msa_pos1`, `msa_pos2` | Alignment columns or ligand positions |
| `n_structures` | Structures with the contact |
| `conservation_score` | Fraction of structures |
| `dominant_type` | Most common interaction type |
| `structures` | Comma-separated structure IDs |

`project_to_structure(id)` returns the shared contacts that structure has, as
dicts with `res1`, `res2`, `type` (its own type), `conservation_score`, and
`n_structures`. `analyze()` returns a dict with network statistics,
`conserved_interactions`, `num_conserved`, `num_structures`,
`conservation_threshold`, `aligned`, `similarity_matrix`, and, when aligned,
`n_shared`.

Each structure's own contact table is `kin.results[id].to_dataframe()`.

## Comparing structures side by side

### `compare()`

`compare()` returns one row per aligned contact found in any structure, with
the residues, type, and occupancy in each. It works for MD topologies (prmtop,
psf, tpr) as well as PDB files.

```python
table = states.compare(min_occupancy=0.5)
print(table["present_in"].value_counts())
changed = table[table["type_changed"]]
```

| Column | Meaning |
|---|---|
| `present_in` | `"all"` (`"both"` for two structures), `"<id> only"`, or the comma-separated IDs that have the contact |
| `ligand` | `True` when either side is a ligand |
| `msa_pos1`, `msa_pos2` | Alignment columns or ligand positions |
| `<id>` | Residues in that structure, e.g. `ASN261-ASP299`; where the contact is absent, the residues at those columns (`-` at a gap) |
| `<id>_type` | Interaction type there; empty where absent |
| `<id>_occupancy` | Fraction of frames there; empty where absent |
| `type_changed` | Present in every structure, with more than one type |

`structures=` limits the table to some structure IDs. A contact below
`min_occupancy` in a structure counts as absent there.

### `subtract()`

`subtract(a, b)` gives the contacts of `a` that `b` lacks, as a
`NetworkOperationResult` numbered for `a`. `a` and `b` can each be one
structure ID or a list; with lists, it gives contacts found in any of `a` and
none of `b`.

```python
only_in_1 = kin.subtract("protein1", "protein2")
print(only_in_1.summary())
only_in_1.visualize("only_in_protein1.pml")   # load protein1 in PyMOL

df = only_in_1.to_dataframe()
print(df[["res1_name", "res1", "res2_name", "res2", "type", "distance", "b_distance"]].head())
```

| Argument | Default | Meaning |
|---|---|---|
| `network_a`, `network_b` | required | Structure ID, or list of IDs. |
| `name_a`, `name_b` | the IDs | Labels for the result. |
| `match_type` | `True` | Also require the same interaction type. A hydrophobic contact and a side-chain–side-chain van der Waals contact on the same columns still count as one. `False` matches by columns only, as `shared_contacts()` does. |
| `site_cutoff` | 1.5 | Distance (Å) at which two waters are the same site. |
| `tolerance` | `None` | Drop van der Waals and hydrophobic contacts whose `b_distance` is within the detector cutoff plus this many Å. |

The table has `msa_pos1`, `msa_pos2`, `res1`, `res2`, `res1_name`,
`res2_name`, `res1_chain`, `res2_chain`, `type`, `distance`, `res1_part`,
`res2_part`, `structure` (which structure of `a` it came from), `b_distance`,
`b_structure`, and `source`. Unlike `kin.visualize()`, `visualize()` here
writes the script to the path as given. See
[Network operations](network-operations.md) for other set operations.

Waters, when the structures were analyzed with `include_waters=True`, are
compared by position: the structures are superposed on CA atoms matched by
alignment column, and a water matches one in the other structure within
`site_cutoff`; its protein partner still matches by column. A topology without
coordinates (prmtop, psf) uses the prepped PDB or PQR that contact analysis
wrote beside it.

#### Borderline contacts

Contacts are detected with hard cutoffs, so a contact can be "missing" from
`b` only because the same residues sit a few hundredths of an Å past the cutoff
there. Each subtracted protein contact reports `b_distance`, the closest
distance between the residues on the same columns in `b`'s structure file,
measured over the atoms the detector uses (side-chain carbons for hydrophobic
contacts, the contact's main-chain or side-chain atoms otherwise).
`b_structure` names the structure it came from. Both are `None` for ligand
contacts, when there is no structure file, or when a column is a gap.

```python
# Drop van der Waals and hydrophobic contacts still within cutoff + 0.5 Å in protein2
only_in_1 = kin.subtract("protein1", "protein2", tolerance=0.5)
print(len(df), "->", only_in_1.n_contacts)
```

`tolerance` never drops hydrogen bonds, salt bridges, or aromatic contacts,
because those also depend on angles or chemistry.

!!! warning "Protonate every structure the same way"
    A hydrogen bond depends on where the hydrogens were placed, so structures
    protonated with different tools can label the same contact a hydrogen bond
    in one and a van der Waals contact in the other, and `subtract()` reports it
    as a difference. See
    [Preparing your system](../getting-started/preparing-inputs.md#protonation).

## Visualization

`visualize()` writes the conserved contacts as PyMOL dashes and residue
spheres, sized by conservation.

```python
paths = kin.visualize("conserved_contacts.pml", structure="protein1", min_conservation=0.8)
print(paths)
# visualization/conserved_contacts_kin_conservation_interactions.pml
# visualization/conserved_contacts_kin_conservation_residues.pml

# Every contact, sized by conservation
kin.visualize("full_network.pml", structure="protein1", min_conservation=0.0)
```

It draws `find_conserved_interactions(min_conservation, structure=...)` in that
structure's numbering, so load that structure in PyMOL. Contacts the structure
lacks are drawn on its residues at the same columns. An aligned network needs
`structure=`. `min_conservation` defaults to `kin.conserved_threshold` (0.5).
`color_by_type=False` draws every dash red, and `ligand_color_by` is passed to
`export_interactions_to_pymol`. See [Visualization](visualization.md).

## Protein path graphs

Conserved contacts alone do not let a path walk the backbone. To rank residues
by betweenness or compute characteristic path length with peptide bonds
included, project the network onto one structure with
[`ProteinPathNetwork`](protein-path.md):

```python
from kinship import ProteinPathNetwork

paths = ProteinPathNetwork.from_kin(kin, topology="protein1.pdb", min_conservation=0.8)
print(paths.rank_nodes().head())
```

On an aligned network, `topology` must be one of the files the network was
built from, or pass `structure="id"` to choose the numbering.

## See also

- [Conservation methods](../concepts/conservation.md)
- [Water networks (WatCon)](watcon.md) for conserved water sites
- [Network operations](network-operations.md) for set operations on networks
- [Visualization](visualization.md)
- [PTP example](../examples/ptp-analysis.md)
