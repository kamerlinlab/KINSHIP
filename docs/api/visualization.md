# API Reference: Visualization Module

::: kinship.visualization

## PyMOL Export Functions

::: kinship.visualization.pymol_export
    options:
      show_source: true
      members:
        - write_dual_pymol
        - export_interactions_to_pymol
        - export_residue_spheres_to_pymol
        - export_graph_paths_to_pymol
        - export_sapt_to_pymol

## Network Operations

::: kinship.visualization.network_operations
    options:
      show_source: true
      members:
        - subtract_networks
        - add_networks
        - intersect_networks
        - symmetric_difference
        - NetworkOperationResult

## Color Mapping

### INTERACTION_COLORS

```python
INTERACTION_COLORS = {
    'hbond': 'blue',
    'salt_bridge': 'yellow',
    'saltbridge': 'yellow',
    'saltbr': 'yellow',
    'hydrophobic': 'red',
    'pi_pi': 'green',
    'pipi': 'green',
    'cation_pi': 'purple',
    'cationpi': 'purple',
    'vdw': 'gray',
    'other': 'white',
    'unknown': 'white',
}
```

## Helper Functions

::: kinship.visualization.pymol_export._generate_pymol_header
    options:
      show_source: true

::: kinship.visualization.pymol_export._get_color
    options:
      show_source: true

::: kinship.visualization.pymol_export._rescale_scores
    options:
      show_source: true

