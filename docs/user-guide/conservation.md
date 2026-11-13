# Choosing a conservation method

KINSHIP keeps several conservation methods because they answer different
questions. Select the mapping that makes endpoint identity comparable before
interpreting a conservation score.

## Identity conservation

Use `IdentityConservation` when every input uses the same chain and residue
numbering, such as replicas of one prepared system. It compares complete
endpoint identities and interaction type. It should not be used directly for
homologues with different numbering.

## Sequence conservation

Use `SequenceConservation` for homologous polymers when evolutionary position
is the desired identity. It maps endpoint positions through a multiple
sequence alignment. The result answers whether an interaction occurs between
corresponding sequence positions, even when PDB numbering differs.

## Structural conservation

Use `StructuralConservation` when sequence correspondence is insufficient but
structures can be superposed reliably. It compares endpoints after mapping
each source's residue numbers onto the reference (`mappings`). The pairing
from a superposition is one such map:

```python
from kinship.alignment import superpose
from kinship.analysis.conservation import StructuralConservation

placed = superpose("reference.pdb", "mobile.pdb")
mapping = {number: ref_number for (_chain, number), (_name, ref_number, _ref_chain)
           in placed.residues.items()}
result = kin.analyze_conservation(
    StructuralConservation(mappings={"mobile": mapping}, reference="reference")
)
```

Inspect alignment coverage before interpreting the result.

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

`KINNetwork` defaults to identity conservation and exposes sequence,
structural, and spatial strategies through `analyze_conservation()`.
`WatConNetwork` defaults to spatial water-site conservation. A compatible
strategy can be supplied directly when a workflow requires a different
definition.
