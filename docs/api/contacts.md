# API Reference: Contacts Module

::: kinship.contacts
    options:
      members: false

## ContactAnalyzer

::: kinship.contacts.contact_analyzer.ContactAnalyzer
    options:
      show_source: true
      members:
        - analyze

## ContactResult

::: kinship.core.contact_result.ContactResult
    options:
      show_source: true
      members:
        - n_interactions
        - n_frames
        - get_occupancies
        - get_scores_for_contact
        - filter_by_type
        - filter_by_occupancy
        - to_dataframe
        - save
        - load

## InteractionType

::: kinship.core.interaction_types.InteractionType
    options:
      show_source: true

## Scorers

### BinaryScorer

::: kinship.contacts.scorers.BinaryScorer
    options:
      show_source: true

### SigmoidScorer

::: kinship.contacts.scorers.SigmoidScorer
    options:
      show_source: true

## Serialization

::: kinship.core.serialization
    options:
      show_source: true
      members:
        - save
        - load
        - save_json
        - load_json
        - save_hdf5
        - load_hdf5
        - save_pickle
        - load_pickle

## Legacy Loaders

::: kinship.contacts.legacy_loaders
    options:
      show_source: true
      members:
        - load_legacy
        - load_kin_pdb
        - load_kif
