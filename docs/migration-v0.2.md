# Migration to the unified architecture

This release intentionally changes lower-level data APIs. The user-facing
`KINNetwork`, `KIFNetwork`, and `WatConNetwork` names remain.

## Interaction endpoints

Construct interactions with `Endpoint` values:

```python
from kinship import Endpoint, Interaction, InteractionType, MoleculeKind

interaction = Interaction(
    Endpoint(MoleculeKind.PROTEIN, "ARG", 42, "A", "sidechain"),
    Endpoint(MoleculeKind.NUCLEIC_ACID, "DG", 8, "B", "base"),
    InteractionType.HBOND,
)
```

Use `interaction.endpoint1`, `interaction.endpoint2`, and `interaction.key`.
Residue numbers and node IDs come from the endpoint: `endpoint.number` and
`endpoint.node_id()`. `Endpoint.from_residue()` infers `MoleculeKind` when
building from residue-like fields.

## Contact results

Import the canonical class from `kinship.contacts.contact_result` or the public
`kinship.contacts` package. Score observations are tied to
`InteractionKey`; use `canonical_scores`, `add_score_channel()`, and
`get_score_channel()`.

## Multiple inputs

Use `InputSource` and `InputCollection`, then either call
`PreparationPipeline.prepare()` explicitly or pass the collection to a
network's `analyze_contacts()` method.

## Networks

Network interaction and score properties are derived from
`network.results`, a mapping of source IDs to `ContactResult`. Add existing
results with `add_result()`. KIN/KIF/WatCon convenience methods call the same
infrastructure.

## Conservation

Replace ambiguous “shared network” selection with an explicit strategy:
identity, sequence/MSA, structural, or spatial site. Existing KIN MSA and
WatCon spatial workflows are represented by `SequenceConservation` and
`SpatialSiteConservation`.

## Visualization

Call `network.visualize(path, format="pymol")`. An aligned `KINNetwork` also needs `structure=`.
Every network now uses the same molecule-aware projection.
