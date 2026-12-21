"""
Contacts that follow a Collective Variable (CV) of the user's choice.

Ranks every protein and nucleic-acid contact in a ContactResult object by its Pearson correlation (r)
with a user-specified CV, using correlations from kinship.analysis.RegressionAnalyzer.calc_linear_correlation().

r is calculated across frames, between a contact's per-frame score and the CV value in the same frame:
    r > 0: the contact score is correlated with the CV
    r < 0: the contact score is anti-correlated with the CV
    |r| says how closely the two follow a straight-line relationship, not how much the contact score changes,
    and r near 0 means no linear relationship (there may still be a non-linear one).
r describes how the two vary together. It does not say at which CV values the contact is present, and it does
not show that one causes the other.

Public functions -
    contact_correlation_table: Puts names, residues, interaction data and occupancies next to per-contact correlations.
    residue_contact_partners:  Returns the rows of contact_correlation_table that involve this residue, turned around
                               so that each row describes the partner residue.
    plot_contact_correlations: Bar chart of the top contacts by |r| (red r > 0, blue r < 0), with occupancy on the right.

Example usage -
    from kinship.analysis import RegressionAnalyzer
    from kinship.core.contact_result import ContactResult
    from kinship.visualization import plot_contact_correlations

    result = ContactResult.load("MarA_contacts.pkl")
    correlations = RegressionAnalyzer(result, target_values=cv).calc_linear_correlation()
    plot_contact_correlations(result, correlations, top_n=10,
                              cv_label="HTH2 helix to B-box distance (Å)",
                              output_path="plots/MarA_contact_correlations")
"""

from pathlib import Path
from typing import TYPE_CHECKING, Sequence, Mapping, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from kinship.chemistry.registry import NUCLEIC_ONE_LETTER, PROTEIN_ONE_LETTER
from kinship.core.endpoints import MoleculeKind

if TYPE_CHECKING:
    import matplotlib.figure
    from kinship.core.contact_result import ContactResult

CONTACT_COLUMNS = ["chain1", "residue1", "name1", "chain2", "residue2", "name2", "type", "parts", "occupancy", "r"]
PARTNER_COLUMNS = ["chain", "residue", "name", "type", "parts", "occupancy", "r"]
INTERACTION_TYPE = {"vdw": "van der Waals", "saltbridge": "Salt Bridge", "hbond": "H-Bond", "hydrophobic": "Hydrophobic",
                    "pipi": "Pi-Pi", "cationpi": "Cation Pi", "halogenbond": "Halogen Bond", "metal": "Metal", 
                    "basepair": "Base Pair", "basestacking": "Base stacking"}
_LOW_COLOR = "#184f95"   # r < 0: contact score tends to fall as the CV rises
_HIGH_COLOR = "#b3261e"  # r > 0: contact score tends to rise with the CV
_TYPE_COLORS = {             # color_by="interaction"
    "saltbridge": "#e6b800",   # yellow
    "hydrophobic": "#b3261e",  # red
    "hbond": "#184f95",        # blue
    "vdw": "#9e9e9e",          # grey
}
_OTHER_TYPE_COLOR = "#7b5ea7"  # any other interaction type (pi-pi, base pair, ...)
_AA_NA_KINDS = {MoleculeKind.PROTEIN, MoleculeKind.NUCLEIC_ACID} #combining protein and nucleic acid for MoleculeKind checks

#Residue-residue pairs having highest correlation with CV
def contact_correlation_table(contact_result: "ContactResult", correlations: Mapping[str,float], *, min_occupancy: float = 0.0) -> pd.DataFrame:
    """
    Puts names, residues, interaction data and occupancies next to per-contact correlations.

    Args:
        contact_result: A ContactResult with per-frame scores.
        correlations: Contact token -> correlation with CV. This is what RegressionAnalyzer.calc_linear_correlation() returns.
        min_occupancy: Leave out contacts present in less than this fraction of frames. Default of 0.0 keeps every contact.

    Returns:
        A DataFrame indexed by contact token, strongest |r| first, with columns for chains, residues, names, (interaction) type,
        parts (of residue taking part in interaction), occupancy (fraction of frames with a score above zero) and r.
    """
    if not 0.0 <= min_occupancy <= 1.0:
        raise ValueError(f"min_occupancy must be between 0 and 1, got {min_occupancy}")

    if contact_result.scores is None or not contact_result.interactions:
        return pd.DataFrame(columns=CONTACT_COLUMNS, index = pd.Index([], name = "token"))

    interactions = contact_result.interaction_index
    occupancy = (contact_result.canonical_scores > 0).mean() #turn scores into boolean, and calculate occupancy of contact.
    rows = {}
    unknown = 0

    for token, r in correlations.items():  #look up token, count unknown tokens and skip non-protein contacts.
        interaction = interactions.get(token)
        if interaction is None:
            unknown += 1
            continue
        first, second = interaction.endpoint1, interaction.endpoint2
        if first.kind not in _AA_NA_KINDS or second.kind not in _AA_NA_KINDS:
            continue
        if occupancy[token] < min_occupancy:
            continue
        if _residue_key(second) < _residue_key(first):
            first, second = second, first #put the lower residue first

        if _residue_key(first) == _residue_key(second):
            continue #this checks if a residue is in contact with itself.

        #One row per dict entry, with the token as the row label.
        rows[token]= {
            "chain1": str(first.chain),
            "residue1": int(first.number),
            "name1": first.name,
            "chain2": str(second.chain),
            "residue2": int(second.number),
            "name2": second.name,
            "type": interaction.interaction_type.value,
            "parts": _parts(first, second),
            "occupancy": float(occupancy[token]),
            "r": float(r),
        }
    if unknown:
        warnings.warn(f"{unknown} correlations did not match a contact in the contact result and hence were skipped.")

    table = pd.DataFrame(list(rows.values()), index = pd.Index(list(rows), name = "token"), columns = CONTACT_COLUMNS)
    return _strongest_first(table)

def residue_contact_partners(contact_result: "ContactResult", residue, correlations: Mapping[str, float], *, min_occupancy: float = 0.0) -> pd.DataFrame:
    """
    The contacts of one residue, strongest correlation with the CV first. 
    
    Returns the rows of contact_correlation_table that involve this residue, turned around so that each row describes the partner residue.

    Args:
        contact_result: The ContactResult the correlations were calculated from.
        residue: (chain, residue number). Plain number works for residues unique to chains or for single chains.
        correlations: Contact token -> correlation with CV. This is what RegressionAnalyzer.calc_linear_correlation() returns.
        min_occupancy: Leave out contacts present in less than this fraction of frames. Default of 0.0 keeps every contact.

    Returns:
        A DataFrame indexed by contact token with columns chain, residue, name (the partner), type,
        parts (this residue's part first), occupancy and r.
    """
    key = _resolve_residue(residue, _residue_names(contact_result))
    table = contact_correlation_table(contact_result, correlations, min_occupancy=min_occupancy)
    return _partners_of(table, key)


def plot_contact_correlations(
        contact_result: "ContactResult",
        correlations: Mapping[str, float],
        *,
        top_n: int = 10,
        min_occupancy: float = 0.0,
        color_by: str = "r",
        sort_by: str = "r",
        cv_label: str = "CV",
        title: Optional[str] = None,
        x_label: Optional[str] = None,
        export_csv: bool = True,
        output_path: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """
    Plot contacts that follow the CV most strongly.

    One horizontal bar per contact, its length on the x-axis the correlation (r) with the CV. Red bars (r > 0) are contacts whose
    score tends to rise as the CV increases, blue bars (r < 0) are contacts whose score tends to fall as the CV increases.
    The top_n contacts by |r| are shown, drawn from the highest r at the top to the lowest at the bottom.
    Column on right is the occupancy of contact (fraction of frames with a score above zero).

    Args:
        contact_result: The ContactResult object the correlations were calculated from.
        correlations: Contact token -> correlation with the CV. This is what RegressionAnalyzer.calc_linear_correlation() returns.
        top_n: How many contacts to show, by largest |r|. Default is top 10 contacts.
        min_occupancy: Leave out contacts present in less than this fraction of frames. Default of 0.0 keeps every contact.
        color_by: Bar colors. "r" (default): red for r > 0, blue for r < 0. "interaction": by interaction type,
                  yellow salt bridge, red hydrophobic, blue H-bond, grey vdW, purple any other type, with a legend.
        sort_by: Order of the bars, top to bottom. "r" (default): highest r first. "occupancy": most frequent contact first.
        cv_label: Name of CV, used in the axis label. Default is "CV".
        title: Plot title. Default is "Contacts that follow CV most strongly".
        x_label: x-axis label. Default is "Correlation of the contact with <cv_label>".
        export_csv: Also save the plotted rows as <output_path>.csv. Default is True. Only used when output_path is given.
        output_path: Path to save the figure to, without extension, e.g. "plots/MarA_correlations" gives
            plots/MarA_correlations.png (and .csv). A .png or .csv extension is accepted and dropped.

    Returns:
        A matplotlib figure, which is empty when there is nothing to draw.
    """
    import matplotlib.pyplot as plt
    if color_by not in ("r", "interaction"):
        raise ValueError(f"color_by must be 'r' or 'interaction', got {color_by!r}")
    if sort_by not in ("r", "occupancy"):
        raise ValueError(f"sort_by must be 'r' or 'occupancy', got {sort_by!r}")
    
    table = contact_correlation_table(contact_result, correlations, min_occupancy = min_occupancy)
    table = table.dropna(subset=['r']).head(top_n)
    table = table.sort_values(sort_by, ascending=False, kind="stable") 
    
    if table.empty:
        warnings.warn("plot_contact_correlations: no protein or nucleic acid contacts with a correlation to the CV. "
                      "Returning an empty figure; nothing was saved.")
        fig, _ = plt.subplots(figsize=(6.0,4.0))
        return fig
    table = table.sort_values("r", ascending=False, kind="stable")

    show_chain = _has_several_chains(contact_result)
    labels = [
        f"{_label((row.chain1, row.residue1), row.name1, show_chain)}-"
        f"{_label((row.chain2, row.residue2), row.name2, show_chain)} "
        f"{INTERACTION_TYPE.get(row.type, row.type)} {row.parts}".rstrip()
        for row in table.itertuples()
    ]
    fig, ax = plt.subplots(figsize=(8.0, 1.6 + 0.3 * len(table)), layout = "constrained")
    if color_by == "interaction":
        colors = [_TYPE_COLORS.get(kind, _OTHER_TYPE_COLOR) for kind in table["type"]]
    else:
        colors = [_HIGH_COLOR if r > 0 else _LOW_COLOR for r in table["r"]]
    _draw_r_bars(ax, table["r"].to_numpy(), labels, table["occupancy"].to_numpy(), colors)
    if color_by == "interaction":
        _add_type_legend(fig, table["type"])
    ax.set_xlabel(x_label if x_label else f"Correlation of the contact with {cv_label}", fontsize=13)
    ax.set_title(title or "Contacts that follow CV most strongly", pad = 22, fontsize = 15, loc = "center")
    if output_path:
        base = Path(output_path)
        if base.suffix.lower() in {".png", ".csv"}:
            base = base.with_suffix("")  # avoid writing name.png.png
        base.parent.mkdir(parents=True, exist_ok=True)
        if export_csv:
            table.assign(occupancy=table["occupancy"].map("{:.2f}".format)).to_csv(f"{base}.csv", index=False)
        fig.savefig(f"{base}.png", dpi = 600, bbox_inches = "tight")
    return fig


#Private helpers
def _residue_key(endpoint) -> Tuple[str, int]:
    """
    (chain, residue number) that identifies one residue across chains.
    """
    return (str(endpoint.chain), int(endpoint.number))

def _residue_names(contact_result) -> dict:
    """
    Returns a dict mapping (chain, residue number) to one-letter codes for protein residues.

    Args:
        contact_result: A ContactResult with per-frame scores.
    """

    names = {}
    for interaction in contact_result.interactions:
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            if endpoint.kind in _AA_NA_KINDS:
                names[_residue_key(endpoint)] = endpoint.name
    return names

def _parts(first, second) -> str:
    """ 
    sc-mc, or '' when parts of AAs/NAs that are interacting are unknown.
    """
    if first.part is None or second.part is None:
        return ""
    return f"{first.part}-{second.part}"

def _flip_parts(parts: str) -> str:
    """
    Flip sc-mc to mc-sc to keep order.
    """
    return "-".join(reversed(parts.split("-"))) if parts else parts

def _strongest_first(table: pd.DataFrame) -> pd.DataFrame:
    """
    Rows sorted by |r|, in descending order to show most correlated interactions. Rows without an r go last.
    """
    order = table["r"].abs().sort_values(ascending=False, kind = "stable", na_position="last").index
    return table.loc[order]

def _resolve_residue(residue, names: dict) -> tuple:
    """
    (chain, number) for a residue given as a tuple or plain number.
    """

    if isinstance(residue, (tuple, list)):
        key = (str(residue[0]), int(residue[1]))
    else:
        matches = [key for key in names if key[1] == int(residue)]
        if len(matches) > 1:
            raise ValueError(
                f"Residue {residue} exists in chains {sorted(chain for chain, _ in matches)}; "
                f"give it as (chain, number), e.g. {matches[0]}."
            )
        key = matches[0] if matches else ("?", int(residue))
    if key not in names:
        raise ValueError(f"residue {residue!r} has no protein or nucleic acid contacts in this result")
    return key

def _partners_of(table: pd.DataFrame, key: tuple) -> pd.DataFrame:
    """
    The rows of a contact table that involve key, described from the key's side.
    """

    chain, number = key
    is_first = (table["chain1"] == chain) & (table["residue1"] == number)
    is_second = (table["chain2"] == chain) & (table["residue2"] == number)
    mine = table [is_first | is_second]
    own_first = is_first[mine.index]
    return pd.DataFrame(
        {
            "chain": mine["chain2"].where(own_first, mine["chain1"]),
            "residue": mine["residue2"].where(own_first, mine["residue1"]),
            "name":mine["name2"].where(own_first, mine["name1"]),
            "type": mine["type"],
            "parts": mine["parts"].where(own_first, mine["parts"].map(_flip_parts)),
            "occupancy": mine["occupancy"],
            "r": mine["r"],
        },
        columns=PARTNER_COLUMNS,
    )

def _has_several_chains(contact_result) -> bool:
    """
    Returns True if protein residues in contact come from more than one chain.
    """
    chains = {
        str(endpoint.chain)
        for interaction in contact_result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.kind == MoleculeKind.PROTEIN
    }
    has_chains = True if len(chains) > 1 else False
    return has_chains

def _label(key: tuple, name: str, show_chain: bool) -> str:
    """
    F181 or A:F181 depending on how many chains there are. Works for both proteins and nucleic acids.
    """
    chain, number = key
    code = NUCLEIC_ONE_LETTER.get(name) or PROTEIN_ONE_LETTER.get(name, "X")
    text = f"{code}{number}"
    return f"{chain}:{text}" if show_chain else text

def _draw_r_bars(ax, r_values, labels, occupancies, colors, rows: Optional[int] = None) -> None:
    """
    Horizontal bars of r from -1 to 1, one color per bar, with occupancy on the right.
    """
    y = np.arange(len(r_values))
    ax.barh(y, r_values, height=0.7, color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=15)
    ax.set_ylim((rows or len(r_values)) - 0.5, -0.5)  # first row on top
    ax.set_xlim(-1.0, 1.0)
    ax.tick_params(axis="x", labelsize=15)
    ax.grid(axis="x", color="#e4e3de", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    side = ax.get_yaxis_transform()  # x as a fraction of the panel, y in rows
    for row, occupancy in zip(y, occupancies):
        ax.text(1.02, row, f"{occupancy:.2f}", transform=side, va="center", fontsize=13, color="#5f5e5a")
    ax.text(1.02, -0.6, "Occupancy", transform=side, va="bottom", fontsize=13, color="#5f5e5a")

def _add_type_legend(fig, types) -> None:
    """
    Legend below the plot with one entry per interaction type shown, in the order the types first appear.
    """
    from matplotlib.patches import Patch

    handles, other = [], False
    for kind in dict.fromkeys(types):  # unique types, first appearance first
        if kind in _TYPE_COLORS:
            handles.append(Patch(color=_TYPE_COLORS[kind], label=INTERACTION_TYPE.get(kind, kind)))
        else:
            other = True
    if other:
        handles.append(Patch(color=_OTHER_TYPE_COLOR, label="Other"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=12)