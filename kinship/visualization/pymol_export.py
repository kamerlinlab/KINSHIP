"""PyMOL scripts for KINSHIP networks.

Every script is built from ``Interaction`` endpoints (or graph nodes turned
into endpoints), so one selection and scoring code path serves all networks:

- ``export_interactions_to_pymol``: one dash per contact, radius by score.
- ``export_residue_spheres_to_pymol``: one sphere per endpoint, size by score.
- ``export_graph_paths_to_pymol``: residue paths through a contact graph.
- ``export_sapt_to_pymol``: residues and ligand atoms colored by SAPT0 energy.
- ``write_dual_pymol``: the dash and sphere scripts a ``visualize()`` writes.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from kinship.core.endpoints import Endpoint, MoleculeKind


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
    'halogenbond': 'orange',
    'metal': 'magenta',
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


def _rescale_scores(scores: Dict, new_min: float = 0.05, new_max: float = 0.3) -> Dict:
    """Linearly map score values onto [new_min, new_max]; equal scores get the midpoint."""
    if not scores:
        return {}
    old_min, old_max = min(scores.values()), max(scores.values())
    if old_max == old_min:
        return {key: (new_max + new_min) / 2 for key in scores}
    span = (new_max - new_min) / (old_max - old_min)
    return {key: round(new_min + (value - old_min) * span, 4) for key, value in scores.items()}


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
    "communication": "Protein-path communication to the sinks.",
    "pairs": (
        "Protein-path routes between residue pairs: representative near-shortest "
        "paths, and a gray corridor of every candidate edge (thicker = more used)."
    ),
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


def _write_script(output_path, script: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script)
    return path


def _pymol_atom(name: str) -> str:
    """Quote an atom name so characters such as ' survive in a PyMOL selection."""
    return '"' + str(name).replace('"', "") + '"'


def _endpoint_selection(endpoint) -> str:
    """Choose a PyMOL anchor appropriate for an entity kind."""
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


def _node_endpoint(node_id: str, data: Optional[dict] = None):
    """Endpoint of a ``NAME-NUM-CHAIN`` graph node; node attributes win over the id."""
    data = data or {}
    parts = str(node_id).split("-")
    name = data.get("name") or (parts[0] if len(parts) >= 3 else "")
    number = data.get("number") or (parts[1] if len(parts) >= 3 else node_id)
    chain = data.get("chain") or (parts[-1] if len(parts) >= 3 else "")
    kind = MoleculeKind.LIGAND if data.get("kind") == MoleculeKind.LIGAND.value else MoleculeKind.PROTEIN
    return Endpoint(kind, str(name), int(number), str(chain))


def _dash(name: str, left: str, right: str, color: str, radius: float) -> str:
    return (
        f"distance {name}, {left}, {right}\n"
        f"set dash_radius, {radius}, {name}\n"
        f"set dash_color, {color}, {name}\n"
    )


def _edge_kinds(graph, left: str, right: str) -> set:
    if not graph.has_edge(left, right):
        return set()
    return set(graph[left][right].get("edge_kind", set()))


def export_graph_paths_to_pymol(
    graph,
    paths: List[List[str]],
    output_path: str,
    *,
    disable_paths: bool = True,
    path_labels: Optional[List[str]] = None,
    score_name: str = "paths",
    path_names: Optional[List[str]] = None,
    corridors: Optional[List[Tuple[str, Dict[frozenset, float]]]] = None,
    parents: Optional[Dict[str, List[str]]] = None,
    collection: str = "All_Paths",
    notes: Sequence[str] = (),
) -> None:
    """Write each residue path as one togglable PyMOL group.

    Every hop of the path is in that group: contacts keep type colors;
    covalent/peptide hops are black. If a hop is both, both dashes are members
    of the same group. Groups are ``path_0001`` onward unless ``path_names``
    are given.

    ``corridors`` are ``(name, {frozenset((u, v)): usage})`` pairs, each
    drawn as one group of gray dashes whose radius follows usage. ``parents``
    groups path and corridor groups (``{parent: [members]}``), and
    ``collection`` groups everything. ``notes`` are written as comments.
    """
    corridors = list(corridors or [])
    script = _generate_pymol_header(score_name)
    for note in notes:
        script += f"# {note}\n"
    script += "# Each path group contains all hops of that path (covalent + contacts).\n"
    script += f"# {len(paths)} path(s) in this file.\n\n"
    nodes = {node for path in paths for node in path}
    nodes.update(node for _, usage in corridors for edge in usage for node in edge)
    endpoints = {node: _node_endpoint(node, graph.nodes.get(node)) for node in nodes}
    script += _ligand_pseudoatoms(endpoints[node] for node in sorted(endpoints))
    group_names = []
    for index, path in enumerate(paths, start=1):
        if len(path) < 2:
            continue
        group = path_names[index - 1] if path_names else f"path_{index:04d}"
        group_names.append(group)
        label = ""
        if path_labels and index - 1 < len(path_labels) and path_labels[index - 1]:
            label = f" [{path_labels[index - 1]}]"
        script += f"# {group}{label}: {len(path) - 1} hops, {' -> '.join(path)}\n"
        members = []
        for edge_index, (left, right) in enumerate(zip(path, path[1:]), start=1):
            left_sel = _endpoint_selection(endpoints[left])
            right_sel = _endpoint_selection(endpoints[right])
            kinds = _edge_kinds(graph, left, right)
            interaction_type = "vdw"
            if graph.has_edge(left, right):
                interaction_type = str(graph[left][right].get("interaction_type", "vdw"))
            drew = False
            if "contact" in kinds:
                contact_name = f"{group}_e{edge_index:02d}_contact"
                script += _dash(contact_name, left_sel, right_sel, _get_color(interaction_type), 0.15)
                members.append(contact_name)
                drew = True
            if "covalent" in kinds:
                bond_name = f"{group}_e{edge_index:02d}_covalent"
                script += _dash(bond_name, left_sel, right_sel, "black", 0.12)
                members.append(bond_name)
                drew = True
            if not drew:
                hop_name = f"{group}_e{edge_index:02d}"
                script += _dash(hop_name, left_sel, right_sel, "gray", 0.10)
                members.append(hop_name)
        if members:
            script += f"group {group}, {' '.join(members)}\n"
            if disable_paths:
                script += f"disable {group}\n"
            script += "\n"
    for name, usage in corridors:
        if not usage:
            continue
        top = max(usage.values())
        script += f"# {name}: {len(usage)} edges; radius follows the share of candidate paths using each\n"
        members = []
        for edge_index, edge in enumerate(sorted(usage, key=lambda key: sorted(key)), start=1):
            left, right = sorted(edge)
            dash = f"{name}_e{edge_index:03d}"
            radius = 0.03 + 0.17 * usage[edge] / top
            script += _dash(
                dash,
                _endpoint_selection(endpoints[left]),
                _endpoint_selection(endpoints[right]),
                "grey50",
                round(radius, 4),
            )
            members.append(dash)
        script += f"group {name}, {' '.join(members)}\n"
        if disable_paths:
            script += f"disable {name}\n"
        script += "\n"
        group_names.append(name)
    top_level = group_names
    if parents:
        for parent, members in parents.items():
            present = [member for member in members if member in group_names]
            if present:
                script += f"group {parent}, {' '.join(present)}\n"
        nested = {member for members in parents.values() for member in members}
        top_level = [name for name in group_names if name not in nested] + list(parents)
    if group_names:
        script += f"group {collection}, {' '.join(top_level)}\n"
        script += f"set dash_gap, 0.00, {collection}\n"
        script += "hide labels\n"
        script += f"# {len(group_names)} groups. Enable one with: enable {group_names[0]}\n"
    _write_script(output_path, script)


def _visualization_location(output_path: str | Path) -> Tuple[Path, str]:
    """Directory and stem for one visualize() call.

    ``results/ptp.pml`` lands in ``results/visualization/`` so KIF, KIN, and
    WatCon scripts are not left beside each other under the same filename.
    """
    path = Path(output_path)
    stem = path.stem if path.suffix.lower() == ".pml" else path.name
    parent = path.parent if str(path.parent) not in {"", "."} else Path(".")
    return parent / "visualization", stem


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
            _rescale_scores(dict(items), new_min=new_min, new_max=new_max)
        )
    return radii


def residue_scores_from_interactions(interactions, scores: Optional[Dict] = None) -> Dict:
    """Max incident interaction score per endpoint. Ligand energies stay on the dashes."""
    best: Dict[str, tuple] = {}
    for interaction in interactions:
        score = _display_score(interaction, scores, ligand_energy=False)[1]
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            key = endpoint.node_id()
            previous = best.get(key)
            if previous is None or score > previous[1]:
                best[key] = (endpoint, score)
    return {endpoint: score for endpoint, score in best.values()}


def _sphere_anchor(endpoint) -> str:
    """Name of the atom a sphere sits on: CA, C4' for nucleic acids, O for waters."""
    if endpoint.atom:
        return str(endpoint.atom)
    if endpoint.kind == MoleculeKind.NUCLEIC_ACID:
        return "C4'"
    if endpoint.kind in {MoleculeKind.WATER, MoleculeKind.WATER_SITE}:
        return "O"
    return "CA"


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
            new_min=min_scale,
            new_max=max_scale,
        )
        scales.update(fixed)
        selections = []
        by_category: Dict[str, list] = {}
        for key, score in residue_scores.items():
            endpoint = key if hasattr(key, "kind") else _node_endpoint(key)
            if _uses_ligand_centroid(endpoint):
                continue
            selection = _endpoint_selection(endpoint)
            anchor = _anchor_scale(
                _sphere_anchor(endpoint), water_site=endpoint.kind == MoleculeKind.WATER_SITE
            )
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
    _write_script(output_path, script)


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
        paths[component] = _write_script(directory / f"{stem}_sapt_{component}.pml", script)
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
) -> List[Path]:
    """Write interaction dashes and residue spheres as ``.pml`` files.

    ``foo.pml`` writes ``visualization/foo_<score_name>_interactions.pml`` and
    ``visualization/foo_<score_name>_residues.pml``. The score name is also
    the first line of each script.

    Dashes come from ``interactions`` and ``scores`` (see
    ``export_interactions_to_pymol``), or from ``write_interactions(path)``.
    Spheres come from ``residue_scores``, by default the best score of each
    endpoint's contacts. ``residue_score_files`` writes one sphere script per
    ``{label: scores}`` entry, ``foo_<label>_residues.pml``, instead.
    ``residue_categories`` and ``category_colors`` color the spheres;
    ``category_scales`` fixes the size of the listed categories.

    Returns the paths written: the interactions script, then each residues script.
    """
    directory, stem = _visualization_location(output_path)
    interactions_path = directory / f"{stem}_{score_name}_interactions.pml"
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
    if residue_score_files is None:
        if residue_scores is None:
            residue_scores = residue_scores_from_interactions(interactions or (), scores)
        residue_score_files = {score_name: residue_scores}
    written = [interactions_path]
    for label, scores_for_file in residue_score_files.items():
        path = directory / f"{stem}_{label}_residues.pml"
        export_residue_spheres_to_pymol(
            scores_for_file or {},
            str(path),
            score_name=label,
            categories=residue_categories,
            category_colors=category_colors,
            category_scales=category_scales,
        )
        written.append(path)
    return written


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
        return [(None, (_endpoint_selection(ends[0]), _endpoint_selection(ends[1])))]
    dashes = []
    for atom_name in atoms:
        pinned = list(ends)
        pinned[ligand_index] = replace(ends[ligand_index], atom=atom_name)
        dashes.append((atom_name, (_endpoint_selection(pinned[0]), _endpoint_selection(pinned[1]))))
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
            script += _dash(dash_name, *selection, color, radii.get(index - 1, 0.15))
    script += _interaction_groups(groups)
    script += "set dash_gap, 0.00, All_Interactions\n"
    script += "set dash_round_ends, off, All_Interactions\n"
    script += "hide labels\n"
    _write_script(output_path, script)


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
