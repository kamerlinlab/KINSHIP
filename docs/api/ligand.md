# API Reference: Ligand Module

::: kinship.ligand

## LigandInteractionAnalyzer

::: kinship.ligand.ligand_analyzer.LigandInteractionAnalyzer
    options:
      show_source: true
      members:
        - analyze_pdb

## LigandInteractionResult

::: kinship.ligand.ligand_analyzer.LigandInteractionResult
    options:
      show_source: true
      members:
        - total_energy
        - get_interactions_by_type
        - get_top_interactions
        - to_interaction_network

## ResidueInteraction

::: kinship.ligand.ligand_analyzer.ResidueInteraction
    options:
      show_source: true

## InteractionClassifier

::: kinship.ligand.interaction_classifier.InteractionClassifier
    options:
      show_source: true
      members:
        - classify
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
