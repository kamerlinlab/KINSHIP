# API Reference: PPN Module

::: kinship.protein_path
    options:
      members: false

See [Protein paths (PPN)](../user-guide/protein-path.md) for the workflow.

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
        - get_shortest_paths
        - visualize
        - classify_nodes
        - rank_nodes
        - to_networkx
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

### traffic_paths

::: kinship.protein_path.communication.traffic_paths
    options:
      show_source: true

### distal_paths

::: kinship.protein_path.communication.distal_paths
    options:
      show_source: true

## Representative paths

::: kinship.protein_path.representative
    options:
      show_source: false
      members: false

### representative_pair_paths

::: kinship.protein_path.representative.representative_pair_paths
    options:
      show_source: true

### pick_by_coverage

::: kinship.protein_path.representative.pick_by_coverage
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
