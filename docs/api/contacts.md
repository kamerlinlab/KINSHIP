# API Reference: Contacts Module

::: kinship.contacts

## ContactAnalyzer

::: kinship.contacts.contact_analyzer.ContactAnalyzer
    options:
      show_source: true
      members:
        - analyze
        - analyze_complex

## ContactResult

::: kinship.contacts.contact_analyzer.ContactResult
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
        - to_network

## InteractionType

::: kinship.contacts.interaction_types.InteractionType
    options:
      show_source: true

## DetectedInteraction

::: kinship.contacts.contact_analyzer.DetectedInteraction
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

::: kinship.contacts.serialization
    options:
      show_source: true
      members:
        - to_json
        - from_json
        - to_hdf5
        - from_hdf5
        - to_pickle
        - from_pickle

## Legacy Loaders

::: kinship.contacts.legacy_loaders
    options:
      show_source: true
      members:
        - load_legacy
        - load_kin_pdb
        - load_kif
