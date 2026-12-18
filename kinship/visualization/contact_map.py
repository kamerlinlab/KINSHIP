"""
Residue-residue contact heatmaps that show how often each pair of protein residues is in contact
across a trajectory. A pair's occupancy is the fraction of frames in which the two residues
have at least one contact of any type. Only counts protein-protein contacts in a single chain.
Needs binary or sigmoid scores, since continuous (legacy KIF) scores are not occupancies.

Public functions-
    residue_contact_matrix: Square, symmetric table of occupancies, indexed by residue number.
    plot_contact_heatmap:   Heatmap of that table with the sequence on both axes. Brighter cells are
                            pairs with higher occupancy.

Example usage-
    from kinship.core.contact_result import ContactResult
    from kinship.visualization import plot_contact_heatmap

    result = ContactResult.load("open_contacts.h5")
    plot_contact_heatmap(result, min_occupancy = 0.1, residue_range = (100, 200),
                         tick_every = 5, title = "Protein A - open contact heatmap",
                         output_path = "plots/open_contacts_heatmap.png")
"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from kinship.chemistry.registry import PROTEIN_ONE_LETTER
from kinship.core.endpoints import MoleculeKind


if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

    from kinship.core.contact_result import ContactResult


def residue_contact_matrix(
        contact_result: "ContactResult",
        *,
        min_occupancy : float = 0.0,
        residue_range : Optional[Tuple[int, int]] = None,
) -> pd.DataFrame:

    """
     Square table of how often each pair of protein residues is in contact.

     Each cell is the fraction of frames in which the two residues have at
     least one contact of any type. The table is symmetric, rows and columns
     are residue numbers, and every number in the range is included, so
     residues without contacts show up as empty rows. Waters, ligands and
     other non-protein partners are left out.

     Args:
         contact_result: A ContactResult with per-frame scores, e.g. from
             ContactResult.load("open_contacts.pkl").
         min_occupancy: Pairs below this occupancy are set to 0. Default 0.0.
         residue_range: (first, last) residue numbers to keep, inclusive.
             Default None uses the lowest to highest residue in a contact.

     Returns:
         A pandas DataFrame indexed by residue number on both axes. Empty when
         the result has no scores or no protein-protein contacts.
    """
    if contact_result.scoring_type == "continuous":
        raise ValueError(
            "residue_contact_matrix needs binary/sigmoid scores, continuous (KIF) scores are not occupancies"
        )
    
    scores = contact_result.scores
    if scores is None or scores.empty or not contact_result.interactions:
        return pd.DataFrame()

    #Keep protein-protein contacts and note the residue pair
    keep, pairs, chains = [], [], set() #keep holds the column positions that are retained
    for index, interaction in enumerate(contact_result.interactions):
        first, second = interaction.endpoint1, interaction.endpoint2
        if first.kind != MoleculeKind.PROTEIN or second.kind != MoleculeKind.PROTEIN:  #exclude waters from residue-only plots
            continue

        keep.append(index)
        pairs.append(tuple(sorted((int(first.number), int(second.number))))) #smalleridx - biggeridx
        chains.update((first.chain, second.chain))

    if not keep:
        return pd.DataFrame()
    if len(chains) > 1:
        raise ValueError("Residue numbers would collide. Only single-chain proteins are supported.")

    #A pair can have several columns (one per interaction type in KIN files),so count a frame once if any of them is present
    present = scores.iloc[:, keep] > 0
    present.columns = pd.MultiIndex.from_tuples(pairs, names=["residue1", "residue2"])
    occupancy = present.T.groupby(level=[0,1]).any().mean(axis=1)

    if residue_range is None:
        numbers = [number for pair in pairs for number in pair]
        residue_range = (min(numbers), max(numbers))

    first_residue, last_residue = residue_range
    if first_residue > last_residue:
        raise ValueError(f"residue range must be (first, last), got {residue_range}")

    residues = list(range(first_residue, last_residue + 1))
    matrix = pd.DataFrame(0.0, index=residues, columns=residues)

    for (residue1, residue2), value in occupancy.items():
        if value < min_occupancy:
            continue
        if residue1 in matrix.index and residue2 in matrix.index:
            matrix.loc[residue1, residue2] = value
            matrix.loc[residue2, residue1] = value
    
    return matrix

def plot_contact_heatmap(
    contact_result: "ContactResult",
    *,
    min_occupancy: float = 0.0,
    residue_range: Optional[Tuple[int, int]] = None,
    tick_every: Optional[int] = None,
    cmap: str = "viridis",
    title: Optional[str] = None,
    ax: Optional["matplotlib.axes.Axes"] = None,
    output_path: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """
    Heatmap of residue-residue contact occupancy, sequence on both axes.

    Brighter cells are residue pairs in contact for more of the trajectory;
    white cells never reached min_occupancy. Built from
    residue_contact_matrix, so only protein-protein contacts are shown.

    Args:
        contact_result: A ContactResult with per-frame scores.
        min_occupancy: Hide pairs below this occupancy. Default 0.0.
        residue_range: (first, last) residue numbers to zoom into.
        tick_every: Label every n-th residue. Default None picks about 30
            labels per axis; use 1 to label every residue when zoomed in.
        cmap: Any matplotlib colormap name. Default "viridis".
        title: Plot title. Default "Residue-residue contact occupancy".
        ax: Draw into this matplotlib Axes instead of a new figure.
        output_path: If given, save the figure there (.png, .pdf, .svg),
            creating parent directories as needed.

    Returns:
        The matplotlib Figure, always returned (empty with a warning when
        there is nothing to draw).

    Example:
        >>> from kinship.core.contact_result import ContactResult
        >>> from kinship.visualization import plot_contact_heatmap
        >>> result = ContactResult.load("open_contacts.pkl")
        >>> fig = plot_contact_heatmap(result, output_path="open_heatmap.png")  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt

    matrix = residue_contact_matrix(
        contact_result, min_occupancy=min_occupancy, residue_range=residue_range
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    if matrix.empty or not matrix.to_numpy().any():
        warnings.warn("No protein-protein contacts to plot (none in residue_range, or none reach min_occupancy).")
        ax.set_title(title or "Residue-residue contact occupancy")
        ax.set_xlabel("Residue number")
        ax.set_ylabel("Residue number")
        return fig

    # No-contact cells are drawn as white to distinguish them from low-occupancy contacts
    values = np.ma.masked_equal(matrix.to_numpy(), 0.0)
    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad(color="white")
    im = ax.imshow(
        values, cmap=colormap, origin="lower", vmin=0.0, vmax=1.0, interpolation="nearest"
    )
    fig.colorbar(im, ax=ax, label="Occupancy (fraction of frames)")

    residues = matrix.index.to_list()
    if tick_every is None:
        tick_every = max(1, len(residues) // 30)
    positions = list(range(0, len(residues), tick_every))
    names = _protein_residue_names(contact_result)
    labels = [_residue_label(residues[position], names) for position in positions]
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Residue number")
    ax.set_ylabel("Residue number")
    ax.set_title(title or "Residue-residue contact occupancy")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=300)

    return fig


#Private helpers
def _protein_residue_names(contact_result: "ContactResult") -> dict:
    """
    Return a dict mapping residue numbers to one-letter codes for protein residues.
    """
    names = {}
    for interaction in contact_result.interactions:
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            if endpoint.kind == MoleculeKind.PROTEIN:
                names[int(endpoint.number)] = endpoint.name
    return names

def _residue_label(number: int, names: dict) -> str:
    """
    One-letter code and number for a residue
    """
    name = names.get(number)
    if name is None:
        return str(number)
    return f"{PROTEIN_ONE_LETTER.get(name, 'X')}{number}"

