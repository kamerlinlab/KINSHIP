# Migration to the unified architecture

This release intentionally changes lower-level data APIs. The user-facing
`KINNetwork`, `KIFNetwork`, and `WatConNetwork` names remain.

## Interaction endpoints

Construct interactions with `EntityRef` endpoints:

```python
from kinship import EntityKind, EntityRef, Interaction, InteractionType

interaction = Interaction(
    endpoint1=EntityRef(EntityKind.PROTEIN, "ARG", 42, "A", "sidechain"),
    endpoint2=EntityRef(EntityKind.NUCLEIC_ACID, "DG", 8, "B", "base"),
    interaction_type=InteractionType.HBOND,
)
```

Use `interaction.endpoint1`, `interaction.endpoint2`, and `interaction.key`.
Legacy residue properties remain readable during migration, but new code
should not use water-specific sidecar dictionaries or residue-number-only
keys.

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

Call `network.visualize(path, format="pymol")` or `network.to_pymol(path)`.
Every network now uses the same molecule-aware projection.
