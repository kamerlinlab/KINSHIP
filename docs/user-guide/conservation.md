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
structures can be superposed reliably. It compares endpoints after structural
residue mapping. Inspect alignment coverage and RMSD before interpreting the
result.

## Spatial-site conservation

Use `SpatialSiteConservation` for waters, solvent hotspots, or other entities
whose physical location matters more than residue numbering. Coordinates must
be in a shared frame or accompanied by structural transforms. WatCon clusters
all static-structure waters with HDBSCAN in one step, then scores site and
edge occupancy as the fraction of structures represented.

## Network defaults

`KINNetwork` defaults to identity conservation and exposes sequence and
structural strategies explicitly. `WatConNetwork` defaults to spatial
water-site conservation. A compatible strategy can be supplied directly when
a workflow requires a different definition.
