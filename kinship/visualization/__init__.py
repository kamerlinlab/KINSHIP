"""
KINSHIP Visualization Module.

Provides tools for exporting interaction networks to visualization formats
and performing network operations (subtraction, addition, intersection).
"""

from kinship.visualization.pymol_export import (
    export_network_to_pymol,
    export_conserved_network_to_pymol,
    export_full_network_to_pymol,
    export_contact_result_to_pymol,
    export_interactions_to_pymol,
    export_graph_paths_to_pymol,
    export_residue_spheres_to_pymol,
    export_sapt_to_pymol,
    write_dual_pymol,
    INTERACTION_COLORS,
)

from kinship.visualization.network_operations import (
    NetworkOperationResult,
    subtract_networks,
    add_networks,
    intersect_networks,
    symmetric_difference,
    filter_by_type,
)

__all__ = [
    # PyMOL export
    "export_network_to_pymol",
    "export_conserved_network_to_pymol",
    "export_full_network_to_pymol",
    "export_contact_result_to_pymol",
    "export_interactions_to_pymol",
    "export_graph_paths_to_pymol",
    "export_residue_spheres_to_pymol",
    "export_sapt_to_pymol",
    "write_dual_pymol",
    "INTERACTION_COLORS",
    # Network operations
    "NetworkOperationResult",
    "subtract_networks",
    "add_networks",
    "intersect_networks",
    "symmetric_difference",
    "filter_by_type",
]
