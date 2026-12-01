# Preparing your system

KINSHIP reads any MDAnalysis-readable structure or trajectory. A few properties
of the input change the results without raising an error, so check them in advance.

## Checklist

| Requirement | Why | Consequence if ignored |
|---|---|---|
| [Hydrogens on every structure](#hydrogens) | Hydrogen bonds use the donor–hydrogen–acceptor angle | Analysis stops with an error |
| [Consistent protonation for every structure you compare](#protonation) | Hydrogen placement sets which contacts are hydrogen bonds | The same contact could differ between structures |
| [Fixed periodic boundary conditions](#periodic-boundaries) | Distances can ignore periodic images | Wrong or missing contacts, **no error** |
| [Charge information for fast trajectory analysis](#topologies-and-charges) | The fast path types contacts from charges | Analysis stops with an error; use `fast=False` |
| [Ligands named with `ligands=`](#ligands) | Only named ligands are analyzed | The ligand is left out, with a warning |

## Hydrogens

Every analyzed structure must contain hydrogen atoms; a structure without them
is rejected. Add them with, for example, `reduce`, `pdb4amber`, `tleap`,
`pdb2gmx`, or PDBFixer.

## Protonation

A hydrogen bond needs a donor–hydrogen–acceptor angle within 45° of linear, so
it depends on where the hydrogens were placed. Structures protonated with
different tools (for example AMBER `tleap` and `reduce`) can differ
at the same heavy-atom geometry. The same contact is then a hydrogen bond in
one structure and a van der Waals contact in the other, and comparisons such
as [`KINNetwork.subtract`](../user-guide/kin.md) report it as a difference.

Protonate every structure you will compare with the same tool and settings.

## Periodic boundaries

Every molecule must be whole on every analyzed frame. Distances are measured
without periodic images, and KINSHIP does not check for split molecules, so a
residue or chain split across the box gives wrong or missing contacts without
an error. Fix the trajectory first:

=== "GROMACS"

    ```bash
    gmx trjconv -s topol.tpr -f traj.xtc -o whole.xtc -pbc mol -center
    ```

=== "cpptraj"

    ```
    parm system.prmtop
    trajin traj.nc
    autoimage
    trajout whole.nc
    ```

=== "MDAnalysis"

    ```python
    import MDAnalysis as mda
    from MDAnalysis.transformations import unwrap

    universe = mda.Universe("system.prmtop", "traj.nc")
    universe.trajectory.add_transformations(unwrap(universe.atoms))
    with mda.Writer("whole.xtc", universe.atoms.n_atoms) as writer:
        for _ in universe.trajectory:
            writer.write(universe.atoms)
    ```

## Topologies and charges

| Input | Needs |
|---|---|
| Single structure (PDB, GRO, ...) | Hydrogens |
| Trajectory, `fast=True` (default) | A topology with charges: prmtop, parm7, tpr, psf, pqr, or mol2 |
| Trajectory, `fast=False` | Any topology MDAnalysis reads |

A trajectory that contains nucleic acid always uses the detailed path
(`fast=False`). See [Trajectory analysis](../user-guide/trajectory.md) for how
the two paths differ.

## Chain IDs and prepped files

Contacts are identified by residue name, number, and chain. When some atoms
have no chain ID, KINSHIP assigns chains and writes the labelled first frame
beside the topology:

- `<stem>_prepped.pdb`, or
- `<stem>_prepped.pqr` for a fast trajectory whose topology carries charges.

The analysis reads that file, and its path is stored in
`result.metadata["prepped_pdb"]`. Load it in PyMOL instead of the original
file so the chains in KINSHIP's PyMOL scripts match.

`kinship.preparation.prep_topology.labelled_universe(topology, trajectory)`
returns a Universe labelled the same way, for your own analysis.

## Which molecules are analyzed

| Molecule | Analyzed |
|---|---|
| Protein | Always |
| DNA and RNA | Always |
| Ligands, cofactors, additives | Only when named with `ligands=` |
| Waters | Only with `include_waters=True` (WatCon includes them by default) |
| Ions and anything else | Never; a warning lists them |

`first_res=` and `last_res=` limit the protein and nucleic-acid residues.

### Ligands

```python
from kinship import ContactAnalyzer

analyzer = ContactAnalyzer()
result = analyzer.analyze("complex.pdb", ligands=["ATP"])                       # residue names
result = analyzer.analyze("complex.pdb", ligands="resname ATP and chainID A")    # a selection
result = analyzer.analyze("complex.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})  # compare different ligands as one
```

A bare string is read as an MDAnalysis selection, so name a single residue as
a list. Ligand atom roles (donor, acceptor, charged, aromatic, hydrophobic)
come from the ligand's bonds and hydrogens, as do its halogen-bond donors and
metal atoms. Name a metal ion (`ligands=["MG"]`) for its coordination to be
found. A warning appears when a ligand has no hydrogens or topology charges
that disagree with its charged groups.

On the fast trajectory path, residues are identified by number, so a ligand
must not share a residue number with a protein or nucleic-acid residue or with
another named ligand.

See [Ligands](../user-guide/ligands.md) for ligand contacts, comparisons with
and without ligands, and AP-Net energies.

### Water names

The default water residue names are HOH, WAT, SOL, H2O, TIP3, TIP4, TIP5, SPC,
and OW. Pass others with `water_names=`:

```python
result = analyzer.analyze("system.prmtop", "traj.nc", include_waters=True, water_names=["T3P"])
```

The water oxygen may be named O, O1, OW, or OH2 (CHARMM TIP3P), and its
hydrogens H1/H2 or HW1/HW2. To change the defaults for every analysis, edit
`DEFAULT_WATER_NAMES`, `WATER_OXYGEN_NAMES`, or `WATER_HYDROGEN_NAMES` in
`kinship/core/endpoints.py`.

### Non-standard residues

Protonation-state names from AMBER, CHARMM, and GROMACS (`HID`/`HIE`/`HIP`,
`HSD`/`HSE`/`HSP`, `LYSH`, `LYSN`, `CYSH`, `CYS2`, `ASPH`, `GLUH`,
`HISA`/`HISB`/`HISD`/`HISE`/`HISH`, and others), phosphoresidues (`SEP`, `TPO`,
`PTR`, `CSP`), and `MSE` are already recognized.

To add another protein residue, such as acetyllysine or norleucine, edit one
file: `kinship/chemistry/custom_residues.py`. Add one `CustomResidue(...)` per
residue name to `CUSTOM_RESIDUES`:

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

Each listed name is then protein everywhere: contact analysis, ProteinPath,
alignment, and sequence separation include it, sequences and alignments use
its `one_letter`, and the detectors type its contacts from the listed atoms.

| Field | Interaction |
|---|---|
| `salt_bridge_positive`, `salt_bridge_negative` | Salt bridge |
| `hbond_donors`, `hbond_acceptors` | Hydrogen bond (backbone N–H and O are already included) |
| `aromatic_rings` (three atoms per ring) | π–π, and the ring side of cation–π |
| `cation_atom` | Cation side of cation–π |
| `hydrophobic` | Hydrophobic (side-chain carbons) |

A field left unset is copied from `like=`, and an empty value (`""`, `[]`,
`{}`, `False`) removes that role. To change a built-in residue, for example to
treat every `HIS` as `HIP`, add `replace=True`. The docstring at the top of
`custom_residues.py` explains every field.

Mistakes fail when KINSHIP is imported: a name listed twice, a name KINSHIP
already defines (without `replace=True`), an unknown `like=`, or a malformed
field. When an analysis runs, KINSHIP warns about a custom residue that lacks a
backbone atom (`N`, `CA`, `C`, `O`) or a heavy atom named in its entry.

Single structures and `fast=False` trajectories use every field. Fast
trajectories use the same entries for salt bridges, hydrophobic contacts, π–π,
and cation–π, but take hydrogen bonds from MDAnalysis geometry instead of
`hbond_donors` and `hbond_acceptors`.

!!! note
    `custom_residues.py` is part of the package source, so a KINSHIP update can
    conflict with your entries. Keep a copy of your list.

A non-standard nucleotide is registered as a `ResidueChemistry` on
`DEFAULT_CHEMISTRY` in `kinship/chemistry/registry.py`; `_nucleotide()` there
builds one from the base donors, acceptors, and ring atoms.
