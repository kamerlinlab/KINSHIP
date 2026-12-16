# API Reference: Ligand Module

::: kinship.ligand
    options:
      members: false

See [Ligands](../user-guide/ligands.md) for the workflow. Geometric ligand
contacts come from `ContactAnalyzer.analyze(ligands=...)`; see the
[Contacts API](contacts.md).

## LigandInteractionAnalyzer

::: kinship.ligand.ligand_analyzer.LigandInteractionAnalyzer
    options:
      show_source: true
      members:
        - __init__
        - analyze_pdb
        - analyze_trajectory

## LigandInteractionResult

::: kinship.ligand.ligand_analyzer.LigandInteractionResult
    options:
      show_source: true
      members:
        - total_energy
        - get_interactions_by_type
        - get_top_interactions
        - summary
        - visualize
        - to_contact_result

## ResidueInteraction

::: kinship.ligand.ligand_analyzer.ResidueInteraction
    options:
      show_source: true

## InteractionClassifier

::: kinship.ligand.interaction_classifier.InteractionClassifier
    options:
      show_source: true
      members:
        - __init__
        - classify_simple

## SAPTComponents

::: kinship.ligand.interaction_classifier.SAPTComponents
    options:
      show_source: true

## APNetPredictor

::: kinship.ligand.apnet_predictor.APNetPredictor
    options:
      show_source: true
      members:
        - predict_pairwise_energies

## AtomPairEnergy

Kept in `LigandInteractionResult.atom_pair_energies` with
`analyze_pdb(..., keep_atom_pairs=True)`.

::: kinship.ligand.apnet_predictor.AtomPairEnergy
    options:
      show_source: true

## APNetIgnoredAtomsWarning

::: kinship.ligand.apnet_predictor.APNetIgnoredAtomsWarning
    options:
      show_source: true
