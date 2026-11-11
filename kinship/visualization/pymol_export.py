"""
PyMOL visualization export for KINSHIP.

Provides functions to export interaction networks to PyMOL-compatible
scripts for 3D visualization.
"""

from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple, Union

from kinship.contacts.constants import DEFAULT_WATER_NAMES


# Interaction type color mapping
INTERACTION_COLORS = {
    'hbond': 'blue',
    'salt_bridge': 'yellow',
    'saltbridge': 'yellow',  # No underscore variant
    'saltbr': 'yellow',
    'hydrophobic': 'red',
    'pi_pi': 'green',
    'pipi': 'green',
    'cation_pi': 'purple',
    'cationpi': 'purple',
    'basepair': 'cyan',
    'basestacking': 'forest',
    'vdw': 'gray',
    'other': 'white',
    'unknown': 'white',
}


def _get_color(interaction_type: str) -> str:
    """Get PyMOL color for an interaction type."""
    return INTERACTION_COLORS.get(interaction_type.lower(), 'red')


# SAPT0 coloring on one diverging scale, as in F-SAPT figures: attractive
# energies are red, zero is light gray, repulsive energies are blue.
SAPT_ATTRACTIVE_RGB = (0.8, 0.1, 0.1)
SAPT_ZERO_RGB = (0.85, 0.85, 0.85)
SAPT_REPULSIVE_RGB = (0.1, 0.1, 0.85)
SAPT_TERMS = ('elst', 'exch', 'ind', 'disp')
SAPT_COMPONENTS = SAPT_TERMS + ('total',)
_SAPT_LABELS = {
    'elst': 'electrostatics',
    'exch': 'exchange',
    'ind': 'induction',
    'disp': 'dispersion',
    'total': 'total',
}
LIGAND_COLOR_MODES = ('type',) + SAPT_COMPONENTS


def sapt_energy_rgb(energy: float, scale: float = 5.0) -> Tuple[float, float, float]:
    """Red (-scale, attractive) through light gray (0) to blue (+scale, repulsive)."""
    fraction = max(-1.0, min(1.0, energy / scale))
    end = SAPT_ATTRACTIVE_RGB if fraction < 0 else SAPT_REPULSIVE_RGB
    return tuple(
        round(zero + (high - zero) * abs(fraction), 3)
        for zero, high in zip(SAPT_ZERO_RGB, end)
    )


def sapt_component(terms: Dict[str, float], component: str) -> float:
    """One SAPT0 term, or their sum for ``"total"``."""
    if component == 'total':
        return sum(float(terms[term]) for term in SAPT_TERMS)
    return float(terms[component])


def _sapt_terms(interaction) -> Optional[Dict[str, float]]:
    """SAPT0 components from a ligand contact's metadata, or None."""
    metadata = interaction.metadata or {}
    if not all(term in metadata for term in SAPT_TERMS):
        return None
    return {term: float(metadata[term]) for term in SAPT_TERMS}


def _sapt_scale_note(component: str, scale: float) -> str:
    return (
        f"SAPT0 {_SAPT_LABELS[component]} (kcal/mol): red = -{scale:g} (attractive), "
        f"gray = 0, blue = +{scale:g} (repulsive); larger values are clamped."
    )


def _rescale_scores(
    scores: Dict[Tuple[int, int], float],
    new_max: float = 0.3,
    new_min: float = 0.05,
) -> Dict[Tuple[int, int], float]:
    """
    Rescale scores to a range suitable for PyMOL visualization.
    
    Args:
        scores: Dict mapping (res1, res2) to score.
        new_max: Maximum value after rescaling.
        new_min: Minimum value after rescaling.
    
    Returns:
        Rescaled scores dict.
    """
    if not scores:
        return {}
    
    values = list(scores.values())
    old_max = max(values)
    old_min = min(values)
    
    if old_max == old_min:
        # All same value, use midpoint
        mid = (new_max + new_min) / 2
        return {k: mid for k in scores}
    
    rescaled = {}
    for key, value in scores.items():
        # Linear rescaling
        scaled = new_min + (value - old_min) * (new_max - new_min) / (old_max - old_min)
        rescaled[key] = round(scaled, 4)
    
    return rescaled


_SCORE_NOTES = {
    "kif_importance": "KIF importance: association of each contact with the trajectory target.",
    "kin_conservation": "KIN conservation: fraction of structures in which the contact is present.",
    "watcon_importance": "WatCon importance: association of each water contact with the trajectory target.",
    "watcon_occupancy": (
        "WatCon occupancy: fraction of frames the contact is present. "
        "Ligand dashes use SAPT energy and are scaled separately."
    ),
    "occupancy": "Occupancy: fraction of frames the contact is present.",
    "betweenness": "Protein-path betweenness of each residue.",
    "degree": "Protein-path degree of each residue.",
    "betweenness_st": (
        "Protein-path source-to-sink betweenness of each residue, "
        "with sources weighted by distance to the sinks."
    ),
    "contact_degree": "Protein-path contact degree of each residue (covalent edges excluded).",
    "paths": "Protein-path dashes. Contact hops keep their type color; covalent hops are black.",
}


def _generate_pymol_header(score_name: Optional[str] = None) -> str:
    """Generate standard PyMOL script header."""
    header = ""
    if score_name:
        note = _SCORE_NOTES.get(score_name, score_name)
        header += f"# Score: {note}\n#\n"
    header += "# KINSHIP Network Visualization Script\n"
    header += "# To use this script:\n"
    header += "# 1. Load your PDB file in PyMOL\n"
    header += "# 2. Run: @filename.pml in the PyMOL command line\n"
    header += "# 3. Make sure this file is in the same directory as the PDB\n"
    header += "#\n"
    header += "# Visualization suggestions (uncomment to use):\n"
    header += "# bg_color white\n"
    header += "# set cartoon_color, grey90\n"
    header += "# set ray_opaque_background, 0\n"
    header += "# set antialias, 2\n"
    header += "# set ray_shadows, 0\n"
    header += "\n"
    return header


def _pymol_atom(name: str) -> str:
    """Quote an atom name so characters such as ' survive in a PyMOL selection."""
    return '"' + str(name).replace('"', "") + '"'


def _endpoint_selection(endpoint) -> str:
    """Choose a PyMOL anchor appropriate for an entity kind."""
    from kinship.core.endpoints import MoleculeKind

    if endpoint.kind == MoleculeKind.WATER_SITE:
        return f"wcl_{endpoint.number}"
    selection = f"resi {endpoint.number}"
    # Chains are those of the analyzed structure, which is the prepped file
    # when chains were assigned. PyMOL stores residue names in uppercase.
    if endpoint.chain:
        selection += f" and chain {endpoint.chain}"
    if endpoint.name:
        selection += f" and resn {endpoint.name.upper()}"
    if endpoint.atom:
        return selection + f" and name {_pymol_atom(endpoint.atom)}"
    if endpoint.kind == MoleculeKind.PROTEIN:
        return selection + " and name CA"
    if endpoint.kind == MoleculeKind.NUCLEIC_ACID:
        return f"({selection}) and name C4'"
    if endpoint.kind == MoleculeKind.WATER:
        return selection + " and name O*"
    # Centroid object. Selecting the whole residue draws a dash to every atom.
    return _ligand_object_name(endpoint)


def _ligand_object_name(endpoint) -> str:
    """``lig_NAME_NUM_CHAIN``, so copies of a ligand in different chains stay apart."""
    name = f"lig_{str(endpoint.name).upper()}_{endpoint.number}"
    return f"{name}_{endpoint.chain}" if endpoint.chain else name


def _ligand_pseudoatom(obj: str, name: str, number, chain: str = "") -> str:
    """A hidden pseudoatom ``obj`` at the center of one ligand's heavy atoms."""
    selection = f"resi {number} and resn {str(name).upper()}"
    if chain:
        selection += f" and chain {chain}"
    chain_option = f", chain={chain}" if chain else ""
    return (
        f"pseudoatom {obj}, {selection} and not name H*, name=C, "
        f"resn={str(name).upper()}, resi={number}{chain_option}\n"
        f"hide everything, {obj}\n"
    )


def _uses_ligand_centroid(endpoint) -> bool:
    from kinship.core.endpoints import MoleculeKind

    return endpoint.kind in {MoleculeKind.LIGAND, MoleculeKind.OTHER} and not endpoint.atom


def _ligand_pseudoatoms(endpoints, skip=()) -> str:
    """One hidden pseudoatom per ligand, at the center of its heavy atoms."""
    skipped = set(skip)
    seen = set()
    lines = []
    for endpoint in endpoints:
        if id(endpoint) in skipped:
            continue
        if not hasattr(endpoint, "kind") or not _uses_ligand_centroid(endpoint):
            continue
        obj = _ligand_object_name(endpoint)
        if obj in seen:
            continue
        seen.add(obj)
        lines.append(_ligand_pseudoatom(obj, endpoint.name, endpoint.number, endpoint.chain))
    return "".join(lines)


def _iter_endpoints(items):
    """Endpoints from interactions, endpoint objects, or a score dict's keys.

    Residue rankings keyed by ``NAME-NUM-CHAIN`` strings are not endpoints.
    """
    for item in items:
        if hasattr(item, "endpoint1"):
            yield item.endpoint1
            yield item.endpoint2
        elif hasattr(item, "kind"):
            yield item


WATER_SITE_COLOR = "white"
# Radius PyMOL gives each water-site pseudoatom; set explicitly so sphere sizes
# do not depend on the PyMOL version's pseudoatom default.
WATER_SITE_VDW = 1.0
# PyMOL van der Waals radii (Å) by element of the atom a sphere is drawn on.
# A sphere's radius is its sphere_scale times this, so scales are divided by
# it to make the same score the same size on a CA, a water O, or a site.
_ANCHOR_VDW = {"C": 1.7, "N": 1.55, "O": 1.52, "P": 1.8, "S": 1.8}
SPHERE_REFERENCE_VDW = _ANCHOR_VDW["C"]


def _anchor_scale(atom_name: Optional[str], water_site: bool = False) -> float:
    """Factor on sphere_scale that makes the drawn radius ``scale × SPHERE_REFERENCE_VDW``."""
    if water_site:
        return SPHERE_REFERENCE_VDW / WATER_SITE_VDW
    element = str(atom_name or "C").lstrip("0123456789")[:1].upper()
    return SPHERE_REFERENCE_VDW / _ANCHOR_VDW.get(element, SPHERE_REFERENCE_VDW)


def _water_site_pseudoatoms(items) -> str:
    """One white sphere per clustered water site, at its center.

    The color is set on each ``wcl_`` object, so it wins over a script-wide
    ``set sphere_color`` and over the red of its O element.
    """
    from kinship.core.endpoints import MoleculeKind

    seen = set()
    lines = []
    for endpoint in _iter_endpoints(items):
        if endpoint.kind != MoleculeKind.WATER_SITE or endpoint.number in seen:
            continue
        if endpoint.coordinate is None:
            continue
        seen.add(endpoint.number)
        x, y, z = endpoint.coordinate
        lines.append(
            f"pseudoatom wcl_{endpoint.number}, pos=[{x:.3f},{y:.3f},{z:.3f}], "
            f"resn=WCL, name=O, vdw={WATER_SITE_VDW}\n"
        )
        lines.append(f"show spheres, wcl_{endpoint.number}\n")
        lines.append(f"hide nonbonded, wcl_{endpoint.number}\n")
        lines.append(f"color {WATER_SITE_COLOR}, wcl_{endpoint.number}\n")
        lines.append(f"set sphere_color, {WATER_SITE_COLOR}, wcl_{endpoint.number}\n")
    return "".join(lines)


def _node_fields(node_id: str, data: Optional[dict] = None):
    """(name, number, chain) of a NAME-NUM-CHAIN graph node."""
    data = data or {}
    number = data.get("number")
    chain = data.get("chain")
    name = data.get("name")
    if number is None or chain is None or name is None:
        parts = str(node_id).split("-")
        if len(parts) >= 3:
            name = name or parts[0]
            number = number or parts[1]
            chain = chain or parts[-1]
    return name, number, chain


def _is_ligand_node(data: Optional[dict]) -> bool:
    return (data or {}).get("kind") == "ligand"


def _node_ligand_object(node_id: str, data: Optional[dict]) -> str:
    name, number, chain = _node_fields(node_id, data)
    base = f"lig_{str(name).upper()}_{number}"
    return f"{base}_{chain}" if chain else base


def _node_anchor(node_id: str, data: Optional[dict] = None) -> str:
    """CA of a residue node, or the centroid pseudoatom of a ligand node."""
    if _is_ligand_node(data):
        return _node_ligand_object(node_id, data)
    return _node_ca_selection(node_id, data)


def _node_ca_selection(node_id: str, data: Optional[dict] = None) -> str:
    """PyMOL CA selection from a NAME-NUM-CHAIN graph node."""
    name, number, chain = _node_fields(node_id, data)
    selection = f"resi {number}"
    if chain:
        selection += f" and chain {chain}"
    if name:
        selection += f" and resn {name}"
    return selection + " and name CA"


def _edge_kinds(graph, left: str, right: str) -> set:
    if not graph.has_edge(left, right):
        return set()
    return set(graph[left][right].get("edge_kind", set()))


def _append_dash(script: str, name: str, left_sel: str, right_sel: str, color: str, radius: float) -> str:
    script += f"distance {name}, {left_sel}, {right_sel}\n"
    script += f"set dash_color, {color}, {name}\n"
    script += f"set dash_radius, {radius}, {name}\n"
    script += f"set dash_gap, 0.00, {name}\n"
    return script


def export_graph_paths_to_pymol(
    graph,
    paths: List[List[str]],
    output_path: str,
    *,
    disable_paths: bool = True,
    path_labels: Optional[List[str]] = None,
    score_name: str = "paths",
) -> None:
    """Write each residue path as one togglable PyMOL group.

    Every hop of the path is in that group: contacts keep type colors;
    covalent/peptide hops are black. If a hop is both, both dashes are members
    of the same group.
    """
    script = _generate_pymol_header(score_name)
    script += "# Each path_* group contains all hops of that path (covalent + contacts).\n"
    script += f"# {len(paths)} path(s) in this file.\n\n"
    ligand_nodes = sorted({
        node for path in paths for node in path if _is_ligand_node(graph.nodes.get(node))
    })
    for node in ligand_nodes:
        data = graph.nodes[node]
        name, number, chain = _node_fields(node, data)
        script += _ligand_pseudoatom(_node_ligand_object(node, data), name, number, chain or "")
    group_names = []
    for index, path in enumerate(paths, start=1):
        if len(path) < 2:
            continue
        group = f"path_{index:04d}"
        group_names.append(group)
        label = ""
        if path_labels and index - 1 < len(path_labels) and path_labels[index - 1]:
            label = f" [{path_labels[index - 1]}]"
        script += f"# {group}{label}: {len(path) - 1} hops, {' -> '.join(path)}\n"
        members = []
        for edge_index, (left, right) in enumerate(zip(path, path[1:]), start=1):
            left_sel = _node_anchor(left, graph.nodes.get(left, {}))
            right_sel = _node_anchor(right, graph.nodes.get(right, {}))
            kinds = _edge_kinds(graph, left, right)
            interaction_type = "vdw"
            if graph.has_edge(left, right):
                interaction_type = str(graph[left][right].get("interaction_type", "vdw"))
            drew = False
            if "contact" in kinds:
                contact_name = f"{group}_e{edge_index:02d}_contact"
                script = _append_dash(
                    script,
                    contact_name,
                    left_sel,
                    right_sel,
                    _get_color(interaction_type),
                    0.15,
                )
                members.append(contact_name)
                drew = True
            if "covalent" in kinds:
                bond_name = f"{group}_e{edge_index:02d}_covalent"
                script = _append_dash(script, bond_name, left_sel, right_sel, "black", 0.12)
                members.append(bond_name)
                drew = True
            if not drew:
                hop_name = f"{group}_e{edge_index:02d}"
                script = _append_dash(script, hop_name, left_sel, right_sel, "gray", 0.10)
                members.append(hop_name)
        if members:
            script += f"group {group}, {' '.join(members)}\n"
            if disable_paths:
                script += f"disable {group}\n"
            script += "\n"
    if group_names:
        script += f"group All_Seed_Paths, {' '.join(group_names)}\n"
        script += "hide labels\n"
        script += f"# {len(group_names)} paths. Enable one with: enable path_0001\n"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(script)


def _visualization_location(output_path: str | Path) -> Tuple[Path, str]:
    """Directory and stem for one visualize() call.

    ``results/ptp.pml`` lands in ``results/visualization/`` so KIF, KIN, and
    WatCon scripts are not left beside each other under the same filename.
    """
    path = Path(output_path)
    stem = path.stem if path.suffix.lower() == ".pml" else path.name
    parent = path.parent if str(path.parent) not in {"", "."} else Path(".")
    return parent / "visualization", stem


def dual_pymol_paths(output_path: str | Path, score_name: str = "occupancy") -> Tuple[Path, Path]:
    """``foo.pml`` → ``visualization/foo_<score>_interactions.pml`` and the residue file."""
    directory, stem = _visualization_location(output_path)
    return (
        directory / f"{stem}_{score_name}_interactions.pml",
        directory / f"{stem}_{score_name}_residues.pml",
    )


def _table_value(scores: Optional[Dict], *keys):
    if not scores:
        return None
    for key in keys:
        if key is None:
            continue
        if key in scores:
            return float(scores[key])
        text = str(key)
        if text != key and text in scores:
            return float(scores[text])
    return None


def _display_score(interaction, scores: Optional[Dict], *, ligand_energy: bool = True) -> tuple[str, float]:
    """Dash score and the family it is rescaled with.

    An explicit per-interaction score wins. Otherwise a ligand contact uses
    attractive SAPT energy, a water contact uses WatCon importance when that
    table was passed, and every other contact uses occupancy. Families are
    rescaled separately because kcal/mol and occupancy are different units.
    """
    mapped = _table_value(
        scores, interaction.key, interaction.key.to_token(), interaction.to_string()
    )
    if mapped is not None:
        return "score", abs(mapped)
    if ligand_energy and "total_energy" in (interaction.metadata or {}):
        return "ligand", max(0.0, -float(interaction.metadata["total_energy"]))
    for endpoint in (interaction.endpoint1, interaction.endpoint2):
        if not endpoint.is_water:
            continue
        info = endpoint.water_info or {}
        water = _table_value(scores, info.get("site_id"), info.get("water_id"), endpoint.number)
        if water is not None:
            return "water", abs(water)
    return "occupancy", float(interaction.occupancy)


def _family_radii(scored, *, new_min: float = 0.05, new_max: float = 0.3) -> Dict[int, float]:
    """Map each selected interaction index to a radius, rescaled within its family."""
    families: Dict[str, list] = {}
    for index, (_interaction, family, score) in enumerate(scored):
        families.setdefault(family, []).append((index, score))
    radii: Dict[int, float] = {}
    for items in families.values():
        radii.update(
            _rescale_scores(
                {index: score for index, score in items},
                new_max=new_max,
                new_min=new_min,
            )
        )
    return radii


def _interaction_score(interaction, scores: Optional[Dict]) -> float:
    """Residue-sphere score. Ligand energies stay on the dashes."""
    return _display_score(interaction, scores, ligand_energy=False)[1]


def residue_scores_from_interactions(interactions, scores: Optional[Dict] = None) -> Dict:
    """Max incident interaction score per endpoint."""
    best: Dict[str, tuple] = {}
    for interaction in interactions:
        score = _interaction_score(interaction, scores)
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            key = endpoint.node_id()
            previous = best.get(key)
            if previous is None or score > previous[1]:
                best[key] = (endpoint, score)
    return {endpoint: score for endpoint, score in best.values()}


def _sphere_anchor(key) -> tuple[str, str]:
    """Residue number and atom name used by KIF-style sphere commands."""
    from kinship.core.endpoints import MoleculeKind

    if hasattr(key, "kind") and hasattr(key, "number"):
        number = str(key.number)
        if getattr(key, "atom", None):
            return number, str(key.atom)
        if key.kind == MoleculeKind.NUCLEIC_ACID:
            return number, "C4'"
        if key.kind in {MoleculeKind.WATER, MoleculeKind.WATER_SITE}:
            return number, "O*"
        return number, "CA"
    parts = str(key).split("-")
    if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
        return parts[1], "CA"
    return str(key), "CA"


def _is_node_id(key) -> bool:
    """True for ``NAME-NUM-CHAIN`` graph node ids."""
    parts = str(key).split("-")
    return isinstance(key, str) and len(parts) == 3 and parts[1].isdigit()


def _pymol_category_colors(category_colors: Dict[str, str]) -> Tuple[Dict[str, str], str]:
    """Replace ``#rrggbb`` colors with ``<label>_color`` names and their ``set_color`` lines."""
    names, script = {}, ""
    for label, color in category_colors.items():
        value = str(color)
        if value.startswith("#") and len(value) == 7:
            r, g, b = (int(value[i:i + 2], 16) / 255 for i in (1, 3, 5))
            names[label] = f"{label}_color"
            script += f"set_color {label}_color, [{r:.3f}, {g:.3f}, {b:.3f}]\n"
        else:
            names[label] = value
    return names, script


def export_residue_spheres_to_pymol(
    residue_scores: Dict,
    output_path: str,
    *,
    min_scale: float = 0.0,
    max_scale: float = 1.0,
    score_name: Optional[str] = None,
    categories: Optional[Dict] = None,
    category_colors: Optional[Dict[str, str]] = None,
    category_scales: Optional[Dict[str, float]] = None,
) -> None:
    """Show spheres on each endpoint's anchor atom.

    Protein uses CA, nucleic acid uses C4', water uses O*. Ligand contacts
    are drawn as atom-level dashes, not a center-of-mass sphere.
    ``sele All_Spheres`` collects the remaining spheres.

    ``categories`` maps keys to a label; each labeled sphere takes its color
    from ``category_colors`` and joins a ``<label>_residues`` selection.
    Colors are PyMOL color names or ``#rrggbb`` hex, which is defined as a
    ``<label>_color`` PyMOL color. Unlabeled spheres stay red. Labels in
    ``category_scales`` get that fixed sphere size and are left out of the
    rescaling of the other scores. A sphere's radius is its scale times
    ``SPHERE_REFERENCE_VDW`` (a CA's radius) on every anchor, so the same
    score is the same size on a residue, a water, or a water site.
    """
    from kinship.core.endpoints import MoleculeKind

    categories = categories or {}
    category_colors = category_colors or {}
    category_scales = category_scales or {}
    script = _generate_pymol_header(score_name)
    script += "# Residue spheres scaled by ranking or interaction score\n"
    script += (
        f"# Sphere radius = scale x {SPHERE_REFERENCE_VDW} A on every anchor "
        "(residue CA, water O, water site)\n"
    )
    if category_colors:
        script += "# Sphere colors: " + ", ".join(
            f"{label} = {color}" for label, color in category_colors.items()
        ) + "\n"
    category_colors, color_defs = _pymol_category_colors(category_colors)
    script += color_defs
    script += "set sphere_color, red\n\n"
    script += _water_site_pseudoatoms(residue_scores)
    if not residue_scores:
        script += "# No scored residues\n"
    else:
        fixed = {
            key: category_scales[categories[key]]
            for key in residue_scores
            if categories.get(key) in category_scales
        }
        scales = _rescale_scores(
            {key: value for key, value in residue_scores.items() if key not in fixed},
            new_max=max_scale,
            new_min=min_scale,
        )
        scales.update(fixed)
        selections = []
        by_category: Dict[str, list] = {}
        for key, score in residue_scores.items():
            if hasattr(key, "kind") and _uses_ligand_centroid(key):
                continue
            if hasattr(key, "kind") and hasattr(key, "number"):
                selection = _endpoint_selection(key)
                anchor = _anchor_scale(
                    _sphere_anchor(key)[1], water_site=key.kind == MoleculeKind.WATER_SITE
                )
            elif _is_node_id(key):
                selection = _node_ca_selection(key)
                anchor = _anchor_scale("CA")
            else:
                number, atom = _sphere_anchor(key)
                selection = f"resi {number} and name {atom}"
                anchor = _anchor_scale(atom)
            # Same score, same drawn radius, whatever atom the sphere sits on.
            size = float(scales[key]) * anchor
            script += f"show spheres, {selection}\n"
            script += f"set sphere_scale, {size:.4f}, {selection}\n"
            label = categories.get(key)
            if label is not None:
                if label in category_colors:
                    script += f"set sphere_color, {category_colors[label]}, {selection}\n"
                by_category.setdefault(label, []).append(f"({selection})")
            script += f"# score: {float(score):.6g}" + (f", {label}" if label else "") + "\n"
            selections.append(f"({selection})")
        if selections:
            script += f"\nsele All_Spheres, {' or '.join(selections)}\n"
        for label, members in by_category.items():
            script += f"sele {label}_residues, {' or '.join(members)}\n"
        if by_category:
            script += "deselect\n"
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script)


def _residue_selection(residue_id: str) -> str:
    """``NAME-NUM-CHAIN`` to a whole-residue PyMOL selection."""
    name, number, *rest = str(residue_id).split("-")
    selection = f"resi {number} and resn {name.upper()}"
    chain = rest[0].strip() if rest else ""
    return selection + (f" and chain {chain}" if chain else "")


def export_sapt_to_pymol(
    output_path: str | Path,
    residue_energies: Dict[str, Dict[str, float]],
    ligand_atom_energies: Dict[str, Dict[str, float]],
    ligand_resname: str,
    ligand_resnum: int,
    *,
    components=SAPT_COMPONENTS,
    scale: float = 5.0,
    nearby: float = 5.0,
) -> Dict[str, Path]:
    """Color the structure by SAPT0 energy, one script per component.

    Each protein residue takes the color of its summed energy with the
    ligand, and each ligand heavy atom (with its hydrogens) the color of its
    summed energy with the protein. Everything else is gray. Run one script
    at a time; each recolors the whole scene.

    Residues with an atom within ``nearby`` Å of the ligand are shown as
    sticks (nonpolar hydrogens hidden), and the view zooms to the ligand
    with that much margin.

    ``foo.pml`` writes ``visualization/foo_sapt_<component>.pml``.
    """
    directory, stem = _visualization_location(output_path)
    directory.mkdir(parents=True, exist_ok=True)
    ligand = f"resi {ligand_resnum} and resn {str(ligand_resname).upper()}"
    paths = {}
    for component in components:
        if component not in SAPT_COMPONENTS:
            raise ValueError(
                f"components must be from {', '.join(SAPT_COMPONENTS)}; got {component!r}"
            )
        total = sum(sapt_component(terms, component) for terms in residue_energies.values())
        script = f"# Score: {_sapt_scale_note(component, scale)}\n"
        script += f"# Interaction energy: {total:.1f} kcal/mol\n#\n"
        script += _generate_pymol_header()
        r, g, b = SAPT_ZERO_RGB
        script += f"set_color sapt_zero, [{r}, {g}, {b}]\n"
        script += "color sapt_zero\n"
        script += f"show sticks, {ligand}\n"
        for index, (residue_id, terms) in enumerate(residue_energies.items(), start=1):
            energy = sapt_component(terms, component)
            color = f"sapt_{component}_r{index}"
            r, g, b = sapt_energy_rgb(energy, scale)
            script += f"# {residue_id}: {energy:.2f}\n"
            script += f"set_color {color}, [{r}, {g}, {b}]\n"
            script += f"color {color}, {_residue_selection(residue_id)}\n"
        for index, (atom_name, terms) in enumerate(ligand_atom_energies.items(), start=1):
            energy = sapt_component(terms, component)
            color = f"sapt_{component}_l{index}"
            atom = f"{ligand} and name {_pymol_atom(atom_name)}"
            r, g, b = sapt_energy_rgb(energy, scale)
            script += f"# ligand {atom_name}: {energy:.2f}\n"
            script += f"set_color {color}, [{r}, {g}, {b}]\n"
            script += f"color {color}, ({atom}) or (hydro and neighbor ({atom}))\n"
        if residue_energies:
            site = " or ".join(f"({_residue_selection(rid)})" for rid in residue_energies)
            script += f"sele sapt_site, {site}\n"
            script += f"sele sapt_nearby, byres (sapt_site within {nearby:g} of ({ligand}))\n"
            script += "show sticks, sapt_nearby\n"
            script += "hide sticks, sapt_nearby and hydro and neighbor elem C\n"
            script += "deselect\n"
        script += f"zoom {ligand}, {nearby:g}\n"
        path = directory / f"{stem}_sapt_{component}.pml"
        path.write_text(script)
        paths[component] = path
    return paths


def write_dual_pymol(
    output_path: str | Path,
    *,
    interactions=None,
    scores: Optional[Dict] = None,
    residue_scores: Optional[Dict] = None,
    residue_score_files: Optional[Dict[str, Dict]] = None,
    min_score: float = 0.0,
    color_by_type: bool = True,
    write_interactions=None,
    score_name: str = "occupancy",
    residue_categories: Optional[Dict] = None,
    category_colors: Optional[Dict[str, str]] = None,
    category_scales: Optional[Dict[str, float]] = None,
    ligand_color_by: str = "type",
) -> Tuple[Path, Path]:
    """Write interaction dashes and residue spheres as ``.pml`` files.

    Files go in a ``visualization`` directory next to ``output_path``. The
    score name is in the filename and the first line of each script.
    ``residue_score_files`` writes one sphere script per entry,
    ``{stem}_{label}_residues.pml``, instead of the single residues file.
    ``residue_categories`` and ``category_colors`` color those spheres;
    ``category_scales`` fixes the size of the listed categories.
    ``ligand_color_by`` colors ligand dashes by a SAPT0 energy; see
    ``export_interactions_to_pymol``.
    """
    directory, stem = _visualization_location(output_path)
    interactions_path = directory / f"{stem}_{score_name}_interactions.pml"
    residues_path = directory / f"{stem}_{score_name}_residues.pml"
    if write_interactions is not None:
        write_interactions(str(interactions_path))
    else:
        export_interactions_to_pymol(
            interactions or (),
            str(interactions_path),
            scores=scores,
            min_score=min_score,
            color_by_type=color_by_type,
            score_name=score_name,
            ligand_color_by=ligand_color_by,
        )
    if residue_score_files is not None:
        for label, scores_for_file in residue_score_files.items():
            export_residue_spheres_to_pymol(
                scores_for_file or {},
                str(directory / f"{stem}_{label}_residues.pml"),
                score_name=label,
                categories=residue_categories,
                category_colors=category_colors,
                category_scales=category_scales,
            )
    else:
        if residue_scores is None:
            residue_scores = residue_scores_from_interactions(interactions or (), scores)
        export_residue_spheres_to_pymol(
            residue_scores,
            str(residues_path),
            score_name=score_name,
            categories=residue_categories,
            category_colors=category_colors,
            category_scales=category_scales,
        )
    return interactions_path, residues_path


def _interaction_dashes(interaction) -> list:
    """One dash, or one per ligand atom recorded across the trajectory.

    An AP-Net contact also records its protein atom; the dash ends there.
    """
    from dataclasses import replace

    metadata = interaction.metadata or {}
    atoms = list(metadata.get("ligand_atoms") or [])
    ends = (interaction.endpoint1, interaction.endpoint2)
    ligand_index = next(
        (index for index, endpoint in enumerate(ends) if _uses_ligand_centroid(endpoint)),
        None,
    )
    protein_atom = metadata.get("protein_atom")
    if protein_atom and ligand_index is not None:
        ends = list(ends)
        ends[1 - ligand_index] = replace(ends[1 - ligand_index], atom=protein_atom)
        ends = tuple(ends)
    if not atoms or ligand_index is None:
        return [(
            None,
            f"{_endpoint_selection(ends[0])}, {_endpoint_selection(ends[1])}",
        )]
    dashes = []
    for atom_name in atoms:
        pinned = list(ends)
        pinned[ligand_index] = replace(ends[ligand_index], atom=atom_name)
        dashes.append((
            atom_name,
            f"{_endpoint_selection(pinned[0])}, {_endpoint_selection(pinned[1])}",
        ))
    return dashes


def export_interactions_to_pymol(
    interactions,
    output_path: str,
    *,
    scores: Optional[Dict] = None,
    min_score: float = 0.0,
    color_by_type: bool = True,
    score_name: Optional[str] = None,
    ligand_color_by: str = "type",
    sapt_scale: float = 5.0,
) -> None:
    """Project molecule-neutral interactions into a PyMOL script.

    Dash radius follows the interaction score. Ligand contacts use attractive
    SAPT energy, water contacts use a WatCon importance score when one was
    passed, and the rest use occupancy. Each of those is scaled on its own
    so a value in kcal/mol is not compared with a fraction of frames.

    ``ligand_color_by`` (``"elst"``, ``"exch"``, ``"ind"``, ``"disp"``, or
    ``"total"``) colors dashes that carry SAPT0 metadata by that energy:
    red at ``-sapt_scale`` kcal/mol, gray at 0, blue at ``+sapt_scale``.
    Other dashes, and every dash with ``"type"``, keep their type color.
    """
    if ligand_color_by not in LIGAND_COLOR_MODES:
        raise ValueError(
            f"ligand_color_by must be one of {', '.join(LIGAND_COLOR_MODES)}; "
            f"got {ligand_color_by!r}"
        )
    score_values = scores or {}
    selected = []
    for interaction in interactions:
        family, score = _display_score(interaction, score_values)
        # min_score is an occupancy/importance cutoff. Ligand energies are
        # already in kcal/mol and were filtered when the contact was built.
        if family != "ligand" and score < min_score:
            continue
        selected.append((interaction, family, score))
    radii = _family_radii(selected)
    script = _generate_pymol_header(score_name)
    if ligand_color_by != "type":
        script += f"# Ligand dash color: {_sapt_scale_note(ligand_color_by, sapt_scale)}\n#\n"
    traced = {
        id(endpoint)
        for interaction, _family, _score in selected
        if (interaction.metadata or {}).get("ligand_atoms")
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if _uses_ligand_centroid(endpoint)
    }
    script += _ligand_pseudoatoms(
        (
            endpoint
            for interaction, _family, _score in selected
            for endpoint in (interaction.endpoint1, interaction.endpoint2)
        ),
        skip=traced,
    )
    script += _water_site_pseudoatoms(
        interaction for interaction, _family, _score in selected
    )
    groups = {"Solute_Interactions": False, "Water_Interactions": False}
    for index, (interaction, family, score) in enumerate(selected, start=1):
        is_water = interaction.endpoint1.is_water or interaction.endpoint2.is_water
        name = f"water_interaction{index}" if is_water else f"interaction{index}"
        groups["Water_Interactions" if is_water else "Solute_Interactions"] = True
        color = _get_color(interaction.interaction_type.value) if color_by_type else "red"
        # PyMOL splits commands on ";" even inside comments.
        script += f"# score: {family} {score:.6g}, key: {interaction.key.to_token()}\n"
        terms = _sapt_terms(interaction) if ligand_color_by != "type" else None
        if terms is not None:
            script += "# SAPT0 kcal/mol: " + " ".join(
                f"{term} {value:.2f}" for term, value in terms.items()
            ) + "\n"
            color = f"sapt_{name}"
            r, g, b = sapt_energy_rgb(sapt_component(terms, ligand_color_by), sapt_scale)
            script += f"set_color {color}, [{r}, {g}, {b}]\n"
        dashes = _interaction_dashes(interaction)
        if len(dashes) > 1:
            script += (
                "# ligand atoms that form this contact across the trajectory: "
                + " ".join(atom_name for atom_name, _selection in dashes)
                + "\n"
            )
        for dash_index, (atom_name, selection) in enumerate(dashes, start=1):
            dash_name = name if len(dashes) == 1 else f"{name}_{dash_index}"
            if atom_name:
                script += f"# ligand atom: {atom_name}\n"
            script += f"distance {dash_name}, {selection}\n"
            script += f"set dash_radius, {radii.get(index - 1, 0.15)}, {dash_name}\n"
            script += f"set dash_color, {color}, {dash_name}\n"
    script += _interaction_groups(groups)
    script += "set dash_gap, 0.00, All_Interactions\n"
    script += "set dash_round_ends, off, All_Interactions\n"
    script += "hide labels\n"
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script)


def _interaction_groups(present: Dict[str, bool]) -> str:
    """Water dashes and water sites in one group, other contacts in another, both in All_Interactions.

    Each group can be toggled on its own in PyMOL.
    """
    members = {
        "Solute_Interactions": "interaction*",
        "Water_Interactions": "water_interaction* wcl_*",
    }
    script = "\n"
    kept = []
    for group, pattern in members.items():
        if present.get(group):
            script += f"group {group}, {pattern}\n"
            kept.append(group)
    if kept:
        script += f"group All_Interactions, {' '.join(kept)}\n"
    return script


def export_network_to_pymol(
    contacts: List[Dict],
    output_path: str,
    weighted: bool = True,
    uniform_radius: float = 0.15,
    min_radius: float = 0.05,
    max_radius: float = 0.3,
    color_by_type: bool = True,
    default_color: str = "red",
) -> None:
    """
    Export an interaction network to a PyMOL script.
    
    Args:
        contacts: List of contact dicts with 'res1', 'res2', 'type',
                 and optionally 'conservation_score' or 'weight'. A side
                 with 'res1_ligand' or 'res2_ligand' set is a ligand; its
                 dash ends at the ligand's heavy-atom center instead of CA.
                 'res1_chain' and 'res2_chain', when given, restrict each
                 side to that chain.
        output_path: Path to save the PyMOL script.
        weighted: If True, vary edge thickness by weight/conservation.
                 If False, use uniform thickness.
        uniform_radius: Radius to use when weighted=False.
        min_radius: Minimum radius when weighted=True.
        max_radius: Maximum radius when weighted=True.
        color_by_type: If True, color edges by interaction type.
        default_color: Color to use if color_by_type=False.
    
    Example:
        >>> contacts = [
        ...     {'res1': 10, 'res2': 50, 'type': 'hbond', 'conservation_score': 1.0},
        ...     {'res1': 20, 'res2': 60, 'type': 'vdw', 'conservation_score': 0.5},
        ... ]
        >>> export_network_to_pymol(contacts, "network.pml", weighted=True)
    """
    if not contacts:
        print(f"Warning: No contacts to export")
        return
    
    # Build score dict if weighted
    if weighted:
        scores = {}
        for c in contacts:
            key = (c['res1'], c['res2'])
            # Try conservation_score first, then weight, then default to 1
            score = c.get('conservation_score', c.get('weight', 1.0))
            scores[key] = score
        
        # Rescale scores to radii
        radii = _rescale_scores(scores, new_max=max_radius, new_min=min_radius)
    
    # Generate script
    script = _generate_pymol_header()

    def residue(contact, side):
        return contact[f'res{side}'], contact.get(f'res{side}_chain') or ""

    def ligand_object(resid, chain):
        return f"lig_{resid}_{chain}" if chain else f"lig_{resid}"

    ligands = sorted({
        residue(contact, side)
        for contact in contacts
        for side in (1, 2)
        if contact.get(f'res{side}_ligand')
    })
    for resid, chain in ligands:
        selection = f"resid {resid}" + (f" and chain {chain}" if chain else "")
        script += f"pseudoatom {ligand_object(resid, chain)}, selection={selection} and not name H*\n"
        script += f"hide everything, {ligand_object(resid, chain)}\n"

    def anchor(contact, side):
        resid, chain = residue(contact, side)
        if contact.get(f'res{side}_ligand'):
            return ligand_object(resid, chain)
        return f"resid {resid}" + (f" and chain {chain}" if chain else "") + " and name CA"

    for i, contact in enumerate(contacts, start=1):
        res1 = contact['res1']
        res2 = contact['res2']
        int_type = contact.get('type', 'unknown')
        
        # Determine radius
        if weighted:
            radius = radii.get((res1, res2), uniform_radius)
        else:
            radius = uniform_radius
        
        # Determine color
        if color_by_type:
            color = _get_color(int_type)
        else:
            color = default_color
        
        # Generate PyMOL commands
        script += f"distance interaction{i}, {anchor(contact, 1)}, {anchor(contact, 2)}\n"
        script += f"set dash_radius, {radius}, interaction{i}\n"
        script += f"set dash_color, {color}, interaction{i}\n"
    
    # Group all interactions
    script += "\n# Group all interactions for easy manipulation\n"
    script += "group All_Interactions, interaction*\n"
    script += "set dash_gap, 0.00, All_Interactions\n"
    script += "set dash_round_ends, on, All_Interactions\n"
    script += "hide labels\n"
    
    # Add legend comment
    script += "\n# Color Legend:\n"
    for int_type, color in INTERACTION_COLORS.items():
        script += f"#   {int_type}: {color}\n"
    
    # Save file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write(script)
    
    print(f"PyMOL script saved to: {output_path}")


def _contact_chains(contact, structure: str) -> Dict[str, str]:
    """``res1_chain``/``res2_chain`` of a shared contact in one structure, when known."""
    chains = getattr(contact, "pdb_chains", {}).get(structure)
    if not chains:
        return {}
    return {"res1_chain": chains[0], "res2_chain": chains[1]}


def export_conserved_network_to_pymol(
    shared_contacts: List,  # List[SharedContact]
    structure: str,
    output_path: str,
    min_conservation: float = 0.8,
    weighted: bool = False,
    **kwargs,
) -> None:
    """
    Export highly conserved contacts to PyMOL.
    
    Args:
        shared_contacts: List of SharedContact objects.
        structure: Structure name to project contacts onto.
        output_path: Path to save the PyMOL script.
        min_conservation: Minimum conservation score to include.
        weighted: If True, vary thickness by conservation.
        **kwargs: Additional arguments passed to export_network_to_pymol.
    """
    # Filter by conservation
    conserved = [c for c in shared_contacts if c.conservation_score >= min_conservation]
    
    # Project to structure
    contacts = []
    for contact in conserved:
        if structure in contact.pdb_positions:
            res1, res2 = contact.pdb_positions[structure]
            contacts.append({
                'res1': res1,
                'res2': res2,
                'type': contact.interaction_types.get(structure, contact.get_dominant_type()),
                'conservation_score': contact.conservation_score,
                'res1_ligand': isinstance(contact.msa_pos1, tuple),
                'res2_ligand': isinstance(contact.msa_pos2, tuple),
                **_contact_chains(contact, structure),
            })
    
    if not contacts:
        print(f"Warning: No conserved contacts found for structure '{structure}'")
        return
    
    export_network_to_pymol(
        contacts=contacts,
        output_path=output_path,
        **{"weighted": weighted, **kwargs},
    )


def export_full_network_to_pymol(
    shared_contacts: List,  # List[SharedContact]
    structure: str,
    output_path: str,
    **kwargs,
) -> None:
    """
    Export full shared network with conservation-weighted edges.
    
    Args:
        shared_contacts: List of SharedContact objects.
        structure: Structure name to project contacts onto.
        output_path: Path to save the PyMOL script.
        **kwargs: Additional arguments passed to export_network_to_pymol.
    """
    # Project all shared contacts to structure
    contacts = []
    for contact in shared_contacts:
        if structure in contact.pdb_positions:
            res1, res2 = contact.pdb_positions[structure]
            contacts.append({
                'res1': res1,
                'res2': res2,
                'type': contact.interaction_types.get(structure, contact.get_dominant_type()),
                'conservation_score': contact.conservation_score,
                'res1_ligand': isinstance(contact.msa_pos1, tuple),
                'res2_ligand': isinstance(contact.msa_pos2, tuple),
                **_contact_chains(contact, structure),
            })
    
    if not contacts:
        print(f"Warning: No shared contacts found for structure '{structure}'")
        return
    
    # Default to weighted for full network
    kwargs.setdefault('weighted', True)
    
    export_network_to_pymol(
        contacts=contacts,
        output_path=output_path,
        **kwargs,
    )


def export_contact_result_to_pymol(
    contact_result,  # ContactResult
    output_path: str,
    weighted: bool = False,
    use_occupancy: bool = True,
    **kwargs,
) -> None:
    """
    Export a ContactResult to PyMOL.
    
    Args:
        contact_result: ContactResult object from ContactAnalyzer.
        output_path: Path to save the PyMOL script.
        weighted: If True, vary thickness by occupancy/score.
        use_occupancy: If True and weighted, use occupancy as weight.
        **kwargs: Additional arguments passed to export_network_to_pymol.
    """
    contacts = []
    
    if use_occupancy and contact_result.scores is not None:
        occupancies = contact_result.get_occupancies()
    else:
        occupancies = {}
    
    for interaction in contact_result.interactions:
        contact_dict = {
            'res1': interaction.endpoint1.number,
            'res2': interaction.endpoint2.number,
            'type': interaction.interaction_type.to_string(),
        }
        
        if weighted:
            label = interaction.to_string()
            contact_dict['weight'] = occupancies.get(label, interaction.occupancy)
        
        contacts.append(contact_dict)
    
    export_network_to_pymol(
        contacts=contacts,
        output_path=output_path,
        **{"weighted": weighted, **kwargs},
    )


# ============================= WATER-SPECIFIC FUNCTIONS =============================

# Extended color mapping for water-specific interactions
WATER_INTERACTION_COLORS = {
    # Protein-water hydrogen bonds
    'water_hbond': 'cyan',
    'water_hydrogen_bond': 'cyan',
    
    # Water-mediated hydrogen bonds
    'water_mediated_hbond': 'lightblue',
    'water_bridged': 'lightblue',
    
    # Protein-water hydrophobic
    'water_hydrophobic': 'orange',
    'water_vdw': 'yellow',
    
    # Water-water interactions
    'water_water_hbond': 'skyblue',
    'water_water_vdw': 'lightyellow',
    
    # Ion/solvent specific
    'ion_protein': 'magenta',
    'solvent_protein': 'limon',
    
    # Fallback to standard colors for compatibility
    'hbond': 'blue',
    'salt_bridge': 'yellow',
    'hydrophobic': 'red',
    'pi_pi': 'green',
    'cation_pi': 'purple',
    'vdw': 'gray',
    'other': 'white',
    'unknown': 'white',
}


def _get_water_color(interaction_type: str) -> str:
    """Get PyMOL color for a water interaction type."""
    return WATER_INTERACTION_COLORS.get(interaction_type.lower(), 'red')


def _get_atom_name(
    residue_name: str,
    is_water: bool = False,
    water_names: Collection[str] = DEFAULT_WATER_NAMES,
) -> str:
    """
    Determine the appropriate atom name for PyMOL distance calculations.

    Args:
        residue_name: Three-letter residue code (e.g., 'GLY', 'HOH')
        is_water: If True, use the water oxygen; if False, use CA atom
        water_names: Residue names treated as water.

    Returns:
        Atom name string for PyMOL commands
    """
    if residue_name.upper() == "WCL":
        return 'O'
    if is_water or _detect_water_residue(residue_name, water_names):
        return 'O*'  # Water oxygen: O, OW, or O1 depending on the water model
    return 'CA'  # Alpha carbon for proteins


def _detect_water_residue(
    residue_name: str,
    water_names: Collection[str] = DEFAULT_WATER_NAMES,
) -> bool:
    """Detect if a residue is water, a water site, or solvent."""
    name = residue_name.upper()
    return name in {str(water).upper() for water in water_names} or name in {"WCL", "O"}


def export_water_network_to_pymol(
    contacts: List[Dict],
    output_path: str,
    weighted: bool = True,
    uniform_radius: float = 0.15,
    min_radius: float = 0.05,
    max_radius: float = 0.3,
    color_by_type: bool = True,
    color_by_conservation: bool = False,
    color_by_importance: bool = False,
    default_color: str = "red",
    min_conservation: Optional[float] = None,
    water_names: Collection[str] = DEFAULT_WATER_NAMES,
) -> None:
    """
    Export a water-specific interaction network to PyMOL.
    
    Handles protein-water, water-water, and water-ion interactions by using
    appropriate atom selections (O for water/solvent, CA for protein).
    
    Args:
        contacts: List of contact dicts with:
            - 'res1': Residue number or name (e.g., '10-GLY-A' or '10')
            - 'res2': Residue number or name (e.g., '500-HOH-B' or '500')
            - 'type': Interaction type (e.g., 'water_hbond', 'hbond')
            - 'res1_name': (optional) Three-letter residue code for res1
            - 'res2_name': (optional) Three-letter residue code for res2
            - 'conservation_score': (optional) Conservation value (0-1)
            - 'importance_score': (optional) Importance value (0-1)
        output_path: Path to save the PyMOL script
        weighted: If True, vary edge thickness by weight/conservation
        uniform_radius: Radius to use when weighted=False
        min_radius: Minimum radius when weighted=True
        max_radius: Maximum radius when weighted=True
        color_by_type: If True, color edges by interaction type
        color_by_conservation: If True, color by conservation score (requires score in contacts)
        color_by_importance: If True, color by importance score (requires score in contacts)
        default_color: Color to use if no type-based coloring
        min_conservation: Filter interactions by minimum conservation threshold
        water_names: Residue names treated as water. Pass the same names
            given to the analysis, for example ``["T3P"]``.
    
    Example:
        >>> contacts = [
        ...     {
        ...         'res1': '10-GLY-A', 'res1_name': 'GLY',
        ...         'res2': '500-HOH-B', 'res2_name': 'HOH',
        ...         'type': 'water_hbond',
        ...         'conservation_score': 0.8,
        ...         'importance_score': 0.65
        ...     },
        ... ]
        >>> export_water_network_to_pymol(
        ...     contacts, "water_network.pml",
        ...     color_by_conservation=True, weighted=True
        ... )
    """
    if not contacts:
        print(f"Warning: No water contacts to export")
        return
    
    # Filter by conservation if threshold provided
    if min_conservation is not None:
        contacts = [c for c in contacts 
                   if c.get('conservation_score', 1.0) >= min_conservation]
        if not contacts:
            print(f"Warning: No contacts meet conservation threshold {min_conservation}")
            return
    
    # Build score dict for weighting
    if weighted:
        scores = {}
        for c in contacts:
            key = (c.get('res1'), c.get('res2'))
            # Priority: conservation_score > importance_score > weight > 1.0
            score = (c.get('conservation_score') or 
                    c.get('importance_score') or 
                    c.get('weight', 1.0))
            scores[key] = score
        
        # Rescale scores to radii
        radii = _rescale_scores(scores, new_max=max_radius, new_min=min_radius)
    
    # Generate script header
    script = _generate_pymol_header()
    script += "# Water network visualization with water-aware atom selection\n\n"
    
    for i, contact in enumerate(contacts, start=1):
        res1 = contact.get('res1', contact.get('res1_num', 'unknown'))
        res2 = contact.get('res2', contact.get('res2_num', 'unknown'))
        res1_name = contact.get('res1_name', '')
        res2_name = contact.get('res2_name', '')
        int_type = contact.get('type', 'unknown')
        
        # Detect if residues are water
        is_res1_water = _detect_water_residue(res1_name, water_names)
        is_res2_water = _detect_water_residue(res2_name, water_names)

        # Get appropriate atom names
        atom1 = _get_atom_name(res1_name, is_res1_water, water_names)
        atom2 = _get_atom_name(res2_name, is_res2_water, water_names)
        
        # Determine radius
        if weighted:
            radius = radii.get((res1, res2), uniform_radius)
        else:
            radius = uniform_radius
        
        # Determine color
        if color_by_conservation and 'conservation_score' in contact:
            # Color by conservation: gradient from red (low) to green (high)
            score = contact['conservation_score']
            color = _get_color_by_gradient(score, 'red', 'green')
        elif color_by_importance and 'importance_score' in contact:
            # Color by importance: gradient from blue (low) to yellow (high)
            score = contact['importance_score']
            color = _get_color_by_gradient(score, 'blue', 'yellow')
        elif color_by_type:
            color = _get_water_color(int_type)
        else:
            color = default_color
        
        # Generate PyMOL commands with water-aware atom selection
        script += f"# Interaction {i}: {res1}({atom1})-{res2}({atom2}) [{int_type}]\n"
        script += f"distance water_int{i}, resi {res1} and name {atom1}, resi {res2} and name {atom2}\n"
        script += f"set dash_radius, {radius}, water_int{i}\n"
        script += f"set dash_color, {color}, water_int{i}\n"
    
    # Group all interactions
    script += "\n# Group all water interactions for easy manipulation\n"
    script += "group Water_Interactions, water_int*\n"
    script += "set dash_gap, 0.00, Water_Interactions\n"
    script += "set dash_round_ends, on, Water_Interactions\n"
    script += "hide labels\n"
    
    # Add legend
    script += "\n# Water Interaction Color Legend:\n"
    for int_type in sorted(set(c.get('type', 'unknown') for c in contacts)):
        color = _get_water_color(int_type)
        script += f"#   {int_type}: {color}\n"
    
    # Add usage notes
    script += "\n# Usage notes:\n"
    script += "#   - Water/solvent atoms use 'O' atom selection\n"
    script += "#   - Protein atoms use 'CA' atom selection\n"
    script += "#   - Use 'show' and 'hide' commands to adjust visibility\n"
    
    if color_by_conservation:
        script += "#   - Edge colors represent conservation (red=rare, green=conserved)\n"
    if color_by_importance:
        script += "#   - Edge colors represent importance (blue=low, yellow=high)\n"
    
    # Save file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write(script)
    
    print(f"Water network PyMOL script saved to: {output_path}")


def _get_color_by_gradient(value: float, color_low: str, color_high: str) -> str:
    """
    Select color from a gradient based on value (0-1).
    
    Simple gradient mapping:
    - 0.0-0.25: color_low
    - 0.25-0.5: intermediate
    - 0.5-0.75: intermediate
    - 0.75-1.0: color_high
    
    Args:
        value: Score value (0-1)
        color_low: Color for low values
        color_high: Color for high values
    
    Returns:
        PyMOL color name
    """
    if value < 0.33:
        return color_low
    elif value < 0.67:
        # Intermediate color (simplified)
        return 'white' if color_low == 'red' and color_high == 'green' else 'white'
    else:
        return color_high
