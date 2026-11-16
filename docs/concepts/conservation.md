# Conservation Methods

A conservation score is the fraction of structures that have a contact, so it
depends on how KINSHIP decides that a contact in one structure is the same as a
contact in another. There are three ways, and the right one depends on whether
the structures share residue numbering and whether you are comparing protein
contacts or waters.

| Method | A contact is the same when | Use for | How |
|---|---|---|---|
| Identity | Both residues (name, number, chain, main chain or side chain) and the interaction type are identical | Replicas, ensembles, or conformers of one prepared system | Unaligned `KINNetwork`, or `analyze_conservation("identity")` |
| Alignment column | Its two residues sit on the same alignment columns, whatever the type | Homologs and mutants with different numbering | Aligned `KINNetwork` (`align()` or `from_structures()`) |
| Spatial site | The waters occupy the same place after superposition | Conserved water sites | `analyze_conservation("spatial")`, `WatConNetwork` |

## Identity

Without an alignment, `KINNetwork` compares complete endpoint identities and
interaction type. Do not use it for homologs with different numbering: the same
contact at residues 45–120 in one protein and 47–122 in another counts as two
different contacts.

```python
from kinship.kin import KINNetwork

kin = KINNetwork("replicas")
kin.add_structure("rep1", topology="protein1.pdb")
kin.add_structure("rep2", topology="protein2.pdb")

conserved = kin.find_conserved_interactions(min_conservation=1.0)

# The same thing as conservation records
result = kin.analyze_conservation("identity")
for record in result.conserved(1.0)[:3]:
    print(record.representative.to_string(), record.score, record.structures)
```

## Alignment column

An aligned `KINNetwork` matches a contact by the pair of alignment columns of
its two residues, so it matches across structures whatever their residue
numbers. The interaction type is not compared: each structure's type is kept on
the shared contact. Named ligands are matched by label, and each structure
keeps its own residue numbers for `visualize(structure=...)`, `subtract()`,
and `compare()`.

```python
kin.align(chain="A")                         # by sequence (pairwise or MUSCLE)
kin.align(chain="A", aligner="structure")    # by structure (CE on CA atoms)
conserved = kin.find_conserved_interactions(min_conservation=0.5, structure="rep1")
shared = kin.shared_contacts(min_structures=2)
```

Align by structure when the sequences are too divergent to align reliably.
Each structure is aligned to the reference (the first, or `reference=`) with CE
(Combinatorial Extension), and residues that superpose onto the same reference
residue share a column. A residue that pairs with no reference residue gets a
column of its own, so it is never counted as conserved. See
[Shared Networks (KIN)](../user-guide/kin.md#aligning) for the alignment
options.

`analyze_conservation()` does not use the alignment. On an aligned network,
use `shared_contacts()` and `find_conserved_interactions()`.

## Spatial site

Use spatial-site conservation for waters, whose location matters more than
residue numbering. Each structure is superposed onto the first with
`kinship.alignment.superpose()`, through its topology: `topologies=`, or by
default the file each result was computed from (the prepped PDB or PQR for a
prmtop or psf). CA atoms are paired by residue number when the structures
share numbering, and by a pairwise sequence alignment otherwise; the
`KINNetwork` alignment is not used. Waters from every structure are then
clustered together with HDBSCAN into shared sites, and site and edge
conservation are the fraction of structures with a water there.

The usual route is [`WatConNetwork`](../user-guide/watcon.md), whose
`analyze_spatial_conservation()` runs this method
(`kinship.watcon.conservation.spatial_conservation`) and whose
`find_conserved_interactions()` returns the conserved water edges.
`KINNetwork.analyze_conservation("spatial", ...)` runs the same method on a
KIN network's results and returns a `ConservationResult`: the water result is
`result.metadata["water_result"]`, its `site_conservation` maps site ID to
fraction of structures, and `result.conserved(0.5)` lists the conserved water
edges. The waters are those in each result's contacts (analyze with
`include_waters=True`) unless `coordinates_by_structure` gives them.

```python
from pathlib import Path
from kinship import KINNetwork

family = KINNetwork("hydrated")
for pdb in sorted(Path("structures").glob("*.pdb")):
    family.add_structure(pdb.stem, topology=str(pdb), include_waters=True)

spatial = family.analyze_conservation("spatial")
water_result = spatial.metadata["water_result"]
print(f"{len(water_result.sites)} water sites")
for record in spatial.conserved(0.5)[:5]:
    print(record.key, f"{record.score:.2f}")
```

| Option | Default | Meaning |
|---|---|---|
| `min_samples` | 10 | Smallest number of waters, summed over all structures, that forms a site. A site holds about one water per structure, so with a few static structures set it to at most the number of structures, or no sites are found. |
| `site_cutoff` | 1.5 | A water belongs to a site within this distance (Å) of its center. |
| `min_conservation` | 0.5 | Edge conservation needed to list an edge as conserved in the water result. |
| `local_density_radius` | 6.0 | Several waters within this radius (Å) share one site's weight when scoring commonality. |
| `match_residues` | `True` | Name the protein residue in a residue–water edge by the reference residue it pairs with in the superposition, so homologs and point mutants share edges. `False` compares residues by name, number, and chain. |
| `transforms` | superpose | `{}` for coordinates already in one frame, or `{structure: (rotation, translation)}` to place them yourself. |
| `topologies` | result files | Structure ID → file to superpose. |
| `coordinates_by_structure` | waters in contacts | Structure ID → water coordinates (N × 3). |

## Custom methods

`analyze_conservation()` also accepts any object with an
`analyze(results)` method that returns a `ConservationResult`, for a workflow
that needs a different definition. See
[`kinship.analysis.conservation`](../api/analysis.md).
