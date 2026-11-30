# API Reference: KIN Module

::: kinship.kin
    options:
      members: false

For the workflow, see [Shared Networks (KIN)](../user-guide/kin.md).
`KINNetwork` also inherits `add_result`, `results`, `without_ligands`, and the
graph methods of [`InteractionNetwork`](core.md).

## KINNetwork

::: kinship.kin.kin_network.KINNetwork
    options:
      show_source: true
      members:
        - __init__
        - from_structures
        - add_structure
        - align
        - is_aligned
        - shared_contacts
        - find_conserved_interactions
        - find_missing_interactions
        - analyze_conservation
        - calculate_network_similarity
        - get_similarity_matrix
        - get_structure_ids
        - compare
        - subtract
        - project_to_structure
        - to_dataframe
        - summary
        - analyze
        - visualize

`subtract` returns a
[`NetworkOperationResult`](visualization.md); `analyze_conservation` returns a
[`ConservationResult`](analysis.md).

## SharedContact

::: kinship.kin.kin_network.SharedContact
    options:
      show_source: true

## Alignment

::: kinship.alignment
    options:
      members: false

### align_sequences

::: kinship.alignment.msa.align_sequences
    options:
      show_source: true

### find_muscle

::: kinship.alignment.msa.find_muscle
    options:
      show_source: true

### pairwise_msa

::: kinship.alignment.msa.pairwise_msa
    options:
      show_source: true

### align_structures

::: kinship.alignment.structure_alignment.align_structures
    options:
      show_source: true

### sequence_from_topology

::: kinship.alignment.sequence_utils.sequence_from_topology
    options:
      show_source: true

### StructureSequence

::: kinship.alignment.sequence_utils.StructureSequence

### join_blocks

::: kinship.alignment.msa.join_blocks
    options:
      show_source: true

### MSAAligner

::: kinship.alignment.msa.MSAAligner
    options:
      show_source: true

### MultipleSequenceAlignment

::: kinship.alignment.msa.MultipleSequenceAlignment
    options:
      show_source: true

### ResidueMapper

::: kinship.alignment.residue_mapping.ResidueMapper
    options:
      show_source: true

### superpose

::: kinship.alignment.superposition.superpose
    options:
      show_source: true

### Superposition

::: kinship.alignment.superposition.Superposition
    options:
      show_source: true

### fit

::: kinship.alignment.superposition.fit
    options:
      show_source: true
