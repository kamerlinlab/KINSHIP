# KINSHIP architecture

KINSHIP uses one preparation and contact model while retaining the familiar
KIN, KIF, and WatCon workflow classes.

```mermaid
flowchart TD
    input[InputCollection] --> preparation[PreparationPipeline]
    preparation --> prepared[PreparedDataset]
    prepared --> analyzer[ContactAnalyzer]
    analyzer --> results[ContactResultCollection]
    results --> kin[KINNetwork]
    results --> kif[KIFNetwork]
    results --> watcon[WatConNetwork]
    kin --> conservation[ConservationStrategy]
    kif --> scoring[RegressionOrClassification]
    watcon --> conservation
    watcon --> scoring
    kin --> pymol[PyMOLProjection]
    kif --> pymol
    watcon --> pymol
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

## Preparation

`InputCollection` contains uniquely named static structures or trajectories.
`PreparationPipeline` loads each source once, applies its selection, classifies
endpoints, and records endpoint-to-atom indexes.

Optional mapping strategies enrich the resulting `PreparedDataset`:

- Identity mapping for already comparable numbering.
- Sequence mapping using an existing or newly generated MSA.
- Structural mapping with rotation/translation transforms.
- Spatial mapping for pre-aligned sites.
- Composite mapping for workflows requiring more than one mapping.

Preparation does not force alignment. The selected downstream conservation
method determines whether MSA, structural, or spatial mapping is required.

## Contact analysis

`ContactAnalyzer` is an orchestrator. It accepts one source through `analyze()`
or a prepared collection through `analyze_collection()`.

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

## ContactResult

`ContactResult` is the canonical analysis artifact. It contains:

- Unique interactions
- Per-sample observation scores
- Named score channels
- Source and analysis metadata

Every observation channel maps one-to-one to interactions through
`InteractionKey`. `ContactResult` provides validation, filtering, merging,
occupancy, DataFrame/CSV-oriented output, and JSON/Pickle/HDF5 serialization.

`ContactResultCollection` is the multi-source form returned by collection
analysis.

## Network facades

`InteractionNetwork` stores `dict[source_id, ContactResult]`. Its aggregate
interaction list, score matrix, graph, and metrics are derived views.

The child classes retain original-code terminology while selecting defaults:

- `KINNetwork`: binary observations and conservation analysis.
- `KIFNetwork`: sigmoid observations and regression/classification.
- `WatConNetwork`: water-inclusive observations, water-site clustering,
  hydration summaries, spatial conservation, geometry, and optional
  importance scoring.

Each facade can run preparation/contact analysis itself or accept an existing
`ContactResult`. Conversion attaches the result without copying it.

## Conservation

Conservation methods share a result contract but remain scientifically
distinct:

- `IdentityConservation` compares complete endpoint identities.
- `SequenceConservation` compares MSA-mapped polymer positions.
- `StructuralConservation` compares structurally mapped positions.
- `SpatialSiteConservation` clusters aligned water or spatial coordinates.

See [Choosing conservation methods](user-guide/conservation.md).

## Scoring

Observation scoring and downstream analysis scoring are separate channels.
KIN, KIF, and WatCon provide presets, but analyzers may consume any compatible
channel. Regression and classification operate on named ContactResult score
channels rather than rebuilding contact matrices in network classes.

## Projection

All network classes project interactions through the shared PyMOL exporter.
Anchor selection depends on `MoleculeKind`: protein CA, nucleic-acid C4',
water/site oxygen, an explicitly named atom, or the complete ligand/other
endpoint. Edge width can represent occupancy, conservation, or importance.
