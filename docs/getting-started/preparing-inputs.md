# Preparing your system

KINSHIP reads any structure or trajectory MDAnalysis can open. A few properties
of the input change the results without raising an error, so check them before
an analysis.

## Checklist

| Requirement | Why | What happens otherwise |
|---|---|---|
| [Hydrogens on every structure](#hydrogens) | Hydrogen bonds use the donor–hydrogen–acceptor angle | Analysis stops with an error |
| [One protonation tool for every structure you compare](#protonation) | Hydrogen placement sets which contacts are hydrogen bonds | The same contact differs between structures |
| [Whole molecules on every frame](#periodic-boundaries) | Distances ignore periodic images | Wrong or missing contacts, **no error** |
| [Charges for fast trajectory analysis](#topologies-and-charges) | The fast path types contacts from charges | Analysis stops with an error; use `fast=False` |
| [Ligands named with `ligands=`](#ligands) | Only named ligands are analyzed | The ligand is left out, with a warning |

## Hydrogens

Every analyzed structure must contain hydrogen atoms; a structure without them
is rejected. Add them with, for example, `reduce`, `pdb4amber`, `tleap`,
`pdb2gmx`, or PDBFixer.

## Protonation

A hydrogen bond needs a donor–hydrogen–acceptor angle within 45° of linear, so
it depends on where the hydrogens were placed. Structures protonated with
different tools (for example AMBER `tleap` and `reduce`) can differ by 20–30°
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
result = analyzer.analyze("complex.pdb", ligands=["ATP"])                       # residue names
result = analyzer.analyze("complex.pdb", ligands="resname ATP and resid 401")   # a selection
result = analyzer.analyze("complex.pdb", ligands={"ATP": "LIG", "ANP": "LIG"})  # compare different ligands as one
```

A bare string is read as an MDAnalysis selection, so name a single residue as
a list. Ligand atom roles (donor, acceptor, charged, aromatic, hydrophobic)
come from the ligand's bonds and hydrogens. A warning appears when a ligand
has halogens (halogen bonds are not detected), no hydrogens, a metal atom
(metal coordination is not detected), or topology charges that disagree with
its charged groups.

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

The water oxygen may be named O, O1, or OW. To change the defaults for every
analysis, edit `DEFAULT_WATER_NAMES` in `kinship/core/endpoints.py`.

### Non-standard residues

Add non-standard protein residues (for example acetyllysine or norleucine) to
`kinship/chemistry/custom_residues.py`. KINSHIP then treats them as protein in
every analysis, alignment, and PyMOL script. The file explains each field and
has examples:

```python
CUSTOM_RESIDUES = [
    CustomResidue("NLE", one_letter="L", like="LEU"),
]
```
