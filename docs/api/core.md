# API Reference: Core

The data model every analysis shares. `ContactResult`, `InteractionType`, and
saving and loading are documented under [Contacts](contacts.md).

## Endpoint

::: kinship.core.endpoints.Endpoint
    options:
      show_source: true

## MoleculeKind

::: kinship.core.endpoints.MoleculeKind
    options:
      show_source: false

## Interaction

::: kinship.core.interaction.Interaction
    options:
      show_source: true

## InteractionKey

::: kinship.core.interaction.InteractionKey
    options:
      show_source: true

## InteractionNetwork

The base class of `KINNetwork`, `KIFNetwork`, `WatConNetwork`, and
`ProteinPathNetwork`.

::: kinship.core.interaction_network.InteractionNetwork
    options:
      show_source: true
      members:
        - from_result
        - add_result
        - results
        - interactions
        - scores
        - without_ligands
        - get_interactions
        - to_dataframe
        - get_residues
        - get_residue_contacts
        - get_contact_partners
        - get_occupancies
        - analyze
        - to_networkx
        - get_shortest_path
        - get_CPL
        - get_clustering_coefficient
        - get_entropy
        - visualize
