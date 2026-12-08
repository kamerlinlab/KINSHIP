# API Reference: KIF Module

::: kinship.kif
    options:
      members: false

## KIFNetwork

::: kinship.kif.kif_network.KIFNetwork
    options:
      show_source: true
      members:
        - from_result
        - add_trajectory
        - add_frame_interactions
        - set_target_type
        - calculate_importance_scores
        - get_top_interactions
        - importance_table
        - importance_to_csv
        - calculate_residue_importance
        - calculate_interaction_frequencies
        - get_n_frames
        - contact_result
        - analyze
        - visualize

The statistics behind `calculate_importance_scores` are documented with
[`RegressionAnalyzer` and `ClassificationAnalyzer`](analysis.md). For the workflow, see
[Key Interactions (KIF)](../user-guide/kif.md).
