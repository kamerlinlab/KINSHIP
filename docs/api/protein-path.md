# API Reference: Protein Path Module

::: kinship.protein_path
    options:
      members: false

See [Protein paths](../user-guide/protein-path.md) for the workflow.

## ProteinPathNetwork

`ProteinPathNetwork` also has the methods of every KINSHIP network, such as
`get_CPL`, `get_shortest_path`, `get_clustering_coefficient`, `get_entropy`,
and `without_ligands`.

::: kinship.protein_path.protein_path_network.ProteinPathNetwork
    options:
      show_source: true
      members:
        - from_structure
        - from_kin
        - from_network
        - add_motion_correlation
        - set_motion_correlation
        - communication_profile
        - communication_paths
        - visualize
        - classify_nodes
        - rank_nodes
        - to_networkx
        - focused_interactions
        - get_residues

## Communication scores

::: kinship.protein_path.communication
    options:
      show_source: false
      members: false

### sink_communication_profile

::: kinship.protein_path.communication.sink_communication_profile
    options:
      show_source: true

### representative_paths

::: kinship.protein_path.communication.representative_paths
    options:
      show_source: true

## Motion correlation

::: kinship.protein_path.correlation
    options:
      show_source: false
      members: false

### residue_motion_correlation

::: kinship.protein_path.correlation.residue_motion_correlation
    options:
      show_source: true

### correlation_from_positions

::: kinship.protein_path.correlation.correlation_from_positions
    options:
      show_source: true

## Shortest paths through seeds

### seed_pair_shortest_paths

`seed_pair_geodesics` is the same function under another name.

::: kinship.protein_path.shortest_paths.seed_pair_shortest_paths
    options:
      show_source: true

### shortest_path_via_node

::: kinship.protein_path.shortest_paths.shortest_path_via_node
    options:
      show_source: true

### select_paths_for_pymol

::: kinship.protein_path.shortest_paths.select_paths_for_pymol
    options:
      show_source: true
