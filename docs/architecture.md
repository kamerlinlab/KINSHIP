# KINSHIP architecture

KINSHIP runs one contact model under the KIN, KIF, WatCon, and ProteinPath
workflow classes.

```mermaid
flowchart TD
    input[topology + trajectory] --> analyzer[ContactAnalyzer.analyze]
    analyzer --> prep[prep_topology: chain IDs, prepped PDB/PQR]
    prep --> analyzer
    analyzer --> result[ContactResult]
    result --> kin[KINNetwork]
    result --> kif[KIFNetwork]
    result --> watcon[WatConNetwork]
    result --> path[ProteinPathNetwork]
    kin --> conservation[ConservationStrategy]
    kif --> scoring[RegressionOrClassification]
    watcon --> conservation
    watcon --> scoring
    kin --> pymol["visualize()"]
    kif --> pymol
    watcon --> pymol
    path --> pymol
```

## Core identities

`Endpoint` is the identity of one interaction side. It records a
`MoleculeKind`, name, number, chain, part, optional atom/coordinate, sequence
position, and extensible attributes. Protein residues, nucleotides, ligands,
ions, waters, and water sites therefore use the same model.

`Interaction` joins two `Endpoint` values with an `InteractionType`, geometry,
occupancy, and metadata. `InteractionKey` is the canonical, order-independent
edge identity. Equality, score columns, graph operations, serialization, and
conservation use that key.

The chemistry registry classifies residues independently of their endpoint
representation. It supplies protein, DNA, RNA, and water atom roles to
detailed detectors.

## Contact analysis

`ContactAnalyzer.analyze(topology, trajectory=None, ...)` takes one structure
or trajectory and returns one `ContactResult`. Before detecting contacts it:

1. Checks that the system has hydrogens.
2. Assigns chain IDs when they are missing (`prep_topology.assign_chain_ids`)
   and writes the labelled first frame beside the topology as
   `<stem>_prepped.pdb`, or `<stem>_prepped.pqr` for a fast trajectory whose
   topology carries charges. Analysis then reads that file, and its path is
   stored in `result.metadata["prepped_pdb"]`.
3. Finds the named `ligands`, perceives their chemistry, and warns about
   residues that are left out.

It then picks a mode: single-frame, detailed trajectory (`fast=False`, or any
nucleic acid), or fast trajectory with individual or clustered waters. Fast
trajectory analysis needs charges.

Detailed analysis generates candidate endpoint pairs and delegates chemistry to
detectors. It supports protein and nucleic-acid interactions, including base
pairing and base stacking.

Fast trajectory analysis is separated into modules for:

- Frame distance scoring
- Hydrogen-bond indexing
- Geometric checks
- Individual-water and water-site handling
- Interaction classification
- Result construction

Fast nucleic-acid chemistry is not yet implemented. Nucleic-acid trajectories
automatically use the detailed detector pipeline instead of protein-only fast
heuristics.

`kinship.preparation.prep_topology` also gives `labelled_universe(topology,
trajectory=None)`, a Universe labelled the same way, and
`coordinate_file(source)`, the file with coordinates for a topology (itself,
or the prepped PDB/PQR written beside a prmtop or psf).

## ContactResult

`ContactResult` is the canonical analysis artifact. It contains:

- Unique interactions
- Per-sample observation scores
- Named score channels
- Source and analysis metadata

Every observation channel maps one-to-one to interactions through
`InteractionKey`. `ContactResult` provides validation, filtering, merging,
occupancy, DataFrame/CSV-oriented output, and JSON/Pickle/HDF5 serialization.

## Network facades

`InteractionNetwork` stores `dict[source_id, ContactResult]`. Its aggregate
interaction list, score matrix, graph, occupancies (`get_occupancies()`), and
metrics (`analyze()`) are derived views. It is the base of every network
class.

The child classes retain original-code terminology while selecting defaults:

- `KINNetwork`: binary observations and conservation analysis.
- `KIFNetwork`: sigmoid observations and regression/classification.
- `WatConNetwork`: water-inclusive observations, water-site clustering,
  hydration summaries, spatial conservation, geometry, and optional
  importance scoring.
- `ProteinPathNetwork`: residue graph for allosteric paths.

Each facade runs `ContactAnalyzer.analyze()` itself through `add_structure()`
or `add_trajectory()`, or attaches an existing `ContactResult` with
`add_result()` without copying it.

## Conservation

Conservation methods share a result contract but remain scientifically
distinct:

- `IdentityConservation` compares complete endpoint identities.
- `SequenceConservation` compares MSA-mapped polymer positions.
- `StructuralConservation` compares structurally mapped positions.
- `SpatialSiteConservation` superposes the structures and clusters their
  water coordinates into shared sites.

See [Choosing conservation methods](user-guide/conservation.md).

## Scoring

Observation scoring and downstream analysis scoring are separate channels.
Analyzers may consume any compatible channel. Regression and classification operate on named ContactResult score
channels rather than rebuilding contact matrices in network classes.

## Superposition

`kinship.alignment.superposition` is the one least-squares fit. `fit()` places
one coordinate set on another; `superpose()` pairs the CA atoms of two
structures (by number when they share numbering, otherwise by sequence
alignment, or by given residue pairs) and fits them. WatCon spatial
conservation, network set operations, KIN MSA-column fits, and ProteinPath
frame alignment all use it.

## Projection

All network classes project interactions through the shared PyMOL exporter.
KIN, KIF, and WatCon `visualize()` write an interactions script and a
residue-sphere script through `write_dual_pymol` and return the paths written.
Anchor selection depends on `MoleculeKind`: protein CA, nucleic-acid C4',
water/site oxygen, an explicitly named atom, or the complete ligand/other
endpoint. Edge width can represent occupancy, conservation, or importance.
