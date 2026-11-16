# Tips and troubleshooting

## Choosing an analysis

| You have | You want | Use |
|---|---|---|
| Static structures of related proteins | Contacts they share, or that differ | [`KINNetwork`](../user-guide/kin.md) |
| A trajectory and a collective variable | Contacts that track it | [`KIFNetwork`](../user-guide/kif.md) |
| Trajectories of two states | Contacts that separate them | [`ClassificationAnalyzer`](../user-guide/kif.md) |
| Structures or a trajectory with waters | Conserved water sites, hydration | [`WatConNetwork`](../user-guide/watcon.md) |
| A structure or trajectory and a functional site | Residues that relay communication to it | [`ProteinPathNetwork`](../user-guide/protein-path.md) |
| A protein–ligand complex | Interaction energy per residue | [`LigandInteractionAnalyzer`](../user-guide/ligands.md) |
| Two results or networks | What one has and the other lacks | [Network operations](../user-guide/network-operations.md) |

## Reading protein and water results together

- High KIN conservation and high KIF importance: a core contact that also
  tracks the conformational change.
- High conservation, low importance: a structural scaffold.
- Low conservation, high importance: a state- or condition-specific contact.
- Keep WatCon results separate. Water contacts are left out of KIN shared
  contacts, and WatCon has its own conservation and importance scores.

## Checking a result

```python
from kinship import KINNetwork

kin = KINNetwork.from_structures(["protein1.pdb", "protein2.pdb"], chain="A")

for structure_id, result in kin.contact_results.items():
    print(f"{structure_id}: {result.n_interactions} contacts, ligands {result.metadata['ligands']}")
print(kin.metadata.get("alignment_method"))
```

A structure with far fewer contacts than the others usually has missing
hydrogens on part of the chain, a different protonation, or a residue range
that was cut by `first_res`/`last_res`.

## Common problems

**No contacts, or only van der Waals contacts.**
Check the residue range (`first_res`, `last_res`) and the hydrogens. On the
fast trajectory path, contacts that are not salt bridges, hydrogen bonds,
hydrophobic, or aromatic are labelled `vdw`; use `fast=False` for the detailed
detectors.

**Contacts are missing or wrong on some frames.**
Molecules must be whole on every frame. KINSHIP measures distances without
periodic images and does not detect split molecules. See
[Periodic boundaries](preparing-inputs.md#periodic-boundaries).

**A ligand is missing from the contacts.**
Ligands are analyzed only when named: `ligands=["LIG"]`. The "Left out of
contact analysis" warning lists every residue that was skipped.

**"share a number with a protein or nucleic-acid residue" or "share a number with each other".**
The fast trajectory path identifies residues by number, so a named ligand
cannot share one with the macromolecule or with another named ligand (for
example ATP 401 in each chain). Renumber the ligands or use `fast=False`.

**"Fast trajectory analysis requires a universe with charge information".**
Use a topology with charges (prmtop, parm7, tpr, psf, pqr, mol2), or
`fast=False`.

**"Stopping: N waters would be included in the contact calculation".**
Trajectory water analysis is capped at `MAX_WATER_MOLECULES` (8200) waters.
Pass `active_region=` to limit the waters to a region, lower
`water_shell_radius`, or raise the cap in `kinship/core/constants.py`. See
[Trajectory analysis](../user-guide/trajectory.md).

**"Number of frames does not match target values".**
`target_values` needs one value per analyzed frame. With `stride=10`, slice
the collective variable the same way: `extract_rmsd(universe)[::10]`.

**`add_trajectory` replaced my previous run.**
A `KIFNetwork` holds one trajectory. Use a new network, or analyze once and
build several networks with `KIFNetwork.from_result(result, target_values=...)`.

**Classification raises an error about classes.**
`ClassificationAnalyzer` compares exactly two states.

**`MUSCLE not found`.**
Aligning three or more structures, or `aligner="muscle"`, needs MUSCLE.
Install it with `conda install -c bioconda muscle` in the environment you run
Python from, or pass `muscle_exe="/path/to/muscle"`. Two structures, and
loading a saved alignment with `MSAAligner().load(...)`, need no MUSCLE.

**Conservation is low across homologs.**
Without `align()`, contacts match only when residue names and numbers are
identical. Align the network (`kin.align()`, or
`kin.align(aligner="structure")` for divergent sequences), or use
`KINNetwork.from_structures`, which aligns.

**Subtraction lists contacts that look the same in both structures.**
Check `b_distance`: a value just past the cutoff is a borderline contact; pass
`tolerance=`. A short polar distance with `type == "vdw"` usually means the
other structure has a hydrogen bond there and the two were protonated
differently.

**`find_conserved_water_interactions` does not return `Interaction` objects.**
It returns the conserved edges of the spatial analysis. Use
`watcon.analyze_spatial_conservation().edges_dataframe()` for a table, or
`find_conserved_water_sites()` for the sites.

**No conserved water sites.**
A site needs at least 10 waters by default, which usually means ten or more
structures. Lower `min_samples`, for example
`watcon.find_conserved_water_sites(min_conservation=0.75, min_samples=3)`
or `watcon.analyze_spatial_conservation(min_samples=3)`.

**The PyMOL script shows nothing, or dashes go nowhere.**
Load the structure first, and use the `_prepped.pdb` file when KINSHIP
assigned chain IDs; residue numbers and chains in the script must match the
loaded structure.

**`ca_only` raises `TypeError`.**
It was removed. Candidate pairs always use CA/C4′/P for the macromolecule;
include ligands with `ligands=`.

**`ContactAnalyzer` rejects `distance_cutoff`.**
It takes `scoring`, `interaction_types`, `min_sequence_separation`,
`max_ca_distance`, and the scorer's parameters (`cutoff` for binary;
`midpoint`, `steepness`, `cutoff` for sigmoid).

**Analysis is slow or runs out of memory.**
Increase `stride`, use `n_jobs` with on-disk files, keep `fast=True` for
protein trajectories, and limit waters with `active_region` or a smaller
`water_shell_radius`.
