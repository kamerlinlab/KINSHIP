# API Reference: Visualization Module

PyMOL export and network operations. See the user guides on
[Visualization](../user-guide/visualization.md) and
[Network operations](../user-guide/network-operations.md).

## PyMOL export

::: kinship.visualization.pymol_export
    options:
      show_source: true
      members:
        - write_dual_pymol
        - export_interactions_to_pymol
        - export_residue_spheres_to_pymol
        - export_graph_paths_to_pymol
        - export_sapt_to_pymol
        - residue_scores_from_interactions
        - sapt_energy_rgb
        - sapt_component

### Colors

`INTERACTION_COLORS` maps an interaction type to a PyMOL color. It is read
each time a script is written, so changing an entry changes later scripts.
A type not listed is drawn red.

```text
INTERACTION_COLORS = {
    'hbond': 'blue',
    'salt_bridge': 'yellow', 'saltbridge': 'yellow', 'saltbr': 'yellow',
    'hydrophobic': 'red',
    'pi_pi': 'green', 'pipi': 'green',
    'cation_pi': 'purple', 'cationpi': 'purple',
    'halogenbond': 'orange',
    'metal': 'magenta',
    'basepair': 'cyan',
    'basestacking': 'forest',
    'vdw': 'gray',
    'other': 'white',
    'unknown': 'white',
}
```

Other constants in `kinship.visualization.pymol_export`:

| Name | Value | Use |
|---|---|---|
| `WATER_SITE_COLOR` | `"white"` | Color of every clustered water site sphere |
| `SPHERE_REFERENCE_VDW` | `1.7` | A sphere's radius is its scale times this (Å) |
| `SAPT_COMPONENTS` | `("elst", "exch", "ind", "disp", "total")` | Components for SAPT0 scripts |
| `LIGAND_COLOR_MODES` | `("type",) + SAPT_COMPONENTS` | Values of `ligand_color_by` |
| `SAPT_ATTRACTIVE_RGB`, `SAPT_ZERO_RGB`, `SAPT_REPULSIVE_RGB` | red, light gray, blue | Ends and middle of the SAPT0 color scale |

## Network operations

::: kinship.visualization.network_operations
    options:
      show_source: true
      members:
        - subtract_networks
        - add_networks
        - intersect_networks
        - symmetric_difference
        - NetworkOperationResult
        - spatial_water_difference

## Graph metrics

The graph methods (`to_networkx`, `get_shortest_path`, `get_CPL`,
`get_clustering_coefficient`, `get_entropy`, `analyze`) belong to
`InteractionNetwork`; see [Core](core.md#interactionnetwork).
