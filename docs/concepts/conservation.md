# Choosing a conservation method

KINSHIP has three ways to decide that a contact is the same in different
structures. Pick the one that makes residue identity comparable before
interpreting a conservation score.

## Identity conservation

Use `IdentityConservation` when every input uses the same chain and residue
numbering, such as replicas of one prepared system. It compares complete
endpoint identities and interaction type. It should not be used directly for
homologues with different numbering.

## Homologs: MSA columns or structure

Homologs with different numbering are compared on an aligned `KINNetwork`:
a contact is the pair of alignment columns of its two residues, so it
matches across structures whatever their residue numbers. Named ligands are
matched by label, and each structure keeps its own residue numbers for
`visualize(structure=...)`, `subtract()`, and `compare()`.

```python
kin.align()                       # by sequence (pairwise or MUSCLE)
kin.align(aligner="structure")    # by structure (CE on CA atoms)
conserved = kin.find_conserved_interactions(min_conservation=0.5)
```

Align by structure when the sequences are too divergent to align
reliably. Each structure is aligned to the reference (the first, or
`reference=`) with CE (Combinatorial Extension), and residues that
superpose onto the same reference residue share a column. A residue that
pairs with no reference residue gets a column of its own, so it is never
counted as conserved. See [Shared networks](../user-guide/kin.md) for the
alignment options.

## Spatial-site conservation

Use `SpatialSiteConservation` for waters whose physical location matters more
than residue numbering. Each structure is superposed onto the first with
`kinship.alignment.superpose()`, through its topology: `topologies=`, or by
default the file each result was computed from (the prepped PDB or PQR for a
prmtop or psf). Waters from every structure are then clustered together with
HDBSCAN (`min_samples`, default 10) into shared sites, and site and edge
conservation are the fraction of structures with a water there.

```python
result = kin.analyze_conservation("spatial", min_conservation=0.5)
water = result.metadata["water_result"]
water.site_conservation          # site ID -> fraction of structures
result.conserved(0.5)            # conserved water edges as records
```

The waters are those in each result's contacts (analyze with
`include_waters=True`) unless `coordinates_by_structure` gives them. Pass
`transforms={}` for coordinates already in one frame, or
`{structure: (rotation, translation)}` to place them yourself. With
`match_residues=True` (the default), a protein residue in a residue–water
edge is named by the reference residue it pairs with in the superposition, so
homologs and point mutants share edges. A water belongs to a site within
`site_cutoff` (1.5 Å) of its center; `local_density_radius` (6 Å) splits one
site's weight among nearby waters when scoring commonality.

`WatConNetwork.analyze_spatial_conservation()` runs the same method
(`kinship.watcon.conservation.spatial_conservation`) on a WatCon network.

## Network defaults

`KINNetwork.analyze_conservation()` runs `"identity"` (the default) or
`"spatial"`; an aligned `KINNetwork` compares homologs by column.
`WatConNetwork` defaults to spatial water-site conservation. A compatible
strategy object can be supplied directly when a workflow requires a
different definition.
