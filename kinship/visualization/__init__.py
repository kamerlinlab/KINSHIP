"""
KINSHIP Visualization Module.

Provides tools for exporting interaction networks to visualization formats
and performing network operations (subtraction, addition, intersection).
"""

from kinship.visualization.pymol_export import (
    export_interactions_to_pymol,
    export_graph_paths_to_pymol,
    export_residue_spheres_to_pymol,
    export_sapt_to_pymol,
    write_dual_pymol,
)

from kinship.visualization.network_operations import (
    NetworkOperationResult,
    subtract_networks,
    add_networks,
    intersect_networks,
    symmetric_difference,
)
from kinship.visualization.contact_map import (
    residue_contact_matrix,
    plot_contact_heatmap,
)
from kinship.visualization.residue_cv import (
    contact_correlation_table,
    residue_contact_partners,
    plot_contact_correlations,
)

__all__ = [
    # PyMOL export
    "export_interactions_to_pymol",
    "export_graph_paths_to_pymol",
    "export_residue_spheres_to_pymol",
    "export_sapt_to_pymol",
    "write_dual_pymol",
    # Network operations
    "NetworkOperationResult",
    "subtract_networks",
    "add_networks",
    "intersect_networks",
    "symmetric_difference",
    # Contact heatmap
    "residue_contact_matrix",
    "plot_contact_heatmap",
    # Contacts that follow a CV
    "contact_correlation_table",
    "residue_contact_partners",
    "plot_contact_correlations",
]
