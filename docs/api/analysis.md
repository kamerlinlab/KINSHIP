# API Reference: Analysis Module

::: kinship.analysis
    options:
      members: false

For the workflow, see [Key Interactions (KIF)](../user-guide/kif.md) and
[Conservation](../concepts/conservation.md).

## Regression

### RegressionAnalyzer

::: kinship.analysis.regression.RegressionAnalyzer
    options:
      show_source: true
      inherited_members: true
      members:
        - calc_linear_correlation
        - calc_mutual_information
        - get_top_interactions
        - get_bottom_interactions
        - to_dataframe
        - to_csv
        - summarize

### analyze_regression

::: kinship.analysis.regression.analyze_regression
    options:
      show_source: true

## Classification

### ClassificationAnalyzer

::: kinship.analysis.classification.ClassificationAnalyzer
    options:
      show_source: true
      inherited_members: true
      members:
        - calc_js_distances
        - calc_mutual_information
        - get_class_statistics
        - get_top_interactions
        - get_bottom_interactions
        - to_dataframe
        - to_csv
        - summarize

### analyze_classification

::: kinship.analysis.classification.analyze_classification
    options:
      show_source: true

## Importance tables

The ranked table behind `KIFNetwork.importance_table()` and
`WatConNetwork.importance_table()`, and the rule for merging overlapping contacts.

::: kinship.analysis.importance_table
    options:
      show_source: true
      members:
        - build_importance_table
        - overlap_group
        - member_tokens

## Collective variables

::: kinship.analysis.collective_variables
    options:
      show_source: true
      members:
        - extract_rmsd
        - extract_distance
        - extract_angle
        - extract_dihedral
        - extract_radius_of_gyration
        - extract_custom
        - normalize_cv

## Conservation

::: kinship.analysis.conservation
    options:
      members: false

Each strategy has an `analyze(results)` method that takes a mapping from structure id to
`ContactResult` and returns a `ConservationResult`.

| Strategy | Matches | Score |
|---|---|---|
| `IdentityConservation` | Contacts with the same identity (residue names, numbers, and chains, interaction type, and main-chain or side-chain parts) | Fraction of structures that contain the contact |
| `SpatialSiteConservation` | Water sites and water edges, after superposing each structure onto the first | Conservation of each water edge, from `kinship.watcon.conservation.spatial_conservation` |

`ConservationResult.conserved(threshold=0.5)` returns the records with a score at or above the
threshold. For homologs with different numbering, align with `KINNetwork.align` first (see
[KIN](kin.md)).

### IdentityConservation

::: kinship.analysis.conservation.strategies.IdentityConservation
    options:
      show_source: true

### SpatialSiteConservation

::: kinship.analysis.conservation.strategies.SpatialSiteConservation
    options:
      show_source: true

### ConservationResult

::: kinship.analysis.conservation.base.ConservationResult
    options:
      show_source: true

### ConservationRecord

::: kinship.analysis.conservation.base.ConservationRecord
    options:
      show_source: true
