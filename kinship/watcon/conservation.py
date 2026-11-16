"""Spatial conservation and commonality analysis for water sites."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Mapping, Optional, Sequence

import numpy as np

from kinship.core.interaction import Interaction
from kinship.core.endpoints import MoleculeKind
from kinship.watcon.models import WaterCommonalityResult
from kinship.water.models import WaterSite
from kinship.alignment.superposition import superpose
from kinship.water.clustering import cluster_sites


def transform_coordinates(
    coordinates: np.ndarray,
    rotation: Optional[np.ndarray] = None,
    translation: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply a structural-alignment transform to water coordinates."""
    values = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    if rotation is not None:
        values = values @ np.asarray(rotation, dtype=float)
    if translation is not None:
        values = values + np.asarray(translation, dtype=float)
    return values


def build_shared_sites(
    coordinates_by_structure: Mapping[str, np.ndarray],
    site_cutoff: float = 1.5,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
    min_samples: int = 10,
) -> tuple[dict[int, WaterSite], dict[str, np.ndarray]]:
    """Cluster waters from every structure together with HDBSCAN.

    ``site_cutoff`` is unused here; callers use it to map waters onto sites.
    """
    names, blocks = [], []
    for structure, coordinates in coordinates_by_structure.items():
        values = np.asarray(coordinates, dtype=float).reshape(-1, 3)
        if transforms and structure in transforms:
            values = transform_coordinates(values, *transforms[structure])
        blocks.append(values)
        names.extend([structure] * len(values))
    empty = {name: np.array([], dtype=int) for name in coordinates_by_structure}
    if not blocks or sum(len(block) for block in blocks) == 0:
        return {}, empty

    combined = np.vstack(blocks)
    clustered = cluster_sites(combined, method="hdbscan", min_samples=min_samples)
    labels = clustered.assignments
    n_structures = len(coordinates_by_structure)
    name_values = np.asarray(names, dtype=object)
    sites: dict[int, WaterSite] = {}
    for site_id, site in clustered.sites.items():
        mask = labels == site_id
        represented = tuple(sorted(set(name_values[mask])))
        sites[int(site_id)] = replace(
            site,
            occupancy=len(represented) / n_structures,
            metadata={**dict(site.metadata), "structures": represented},
        )

    assignments: dict[str, np.ndarray] = {}
    offset = 0
    for structure, block in zip(coordinates_by_structure, blocks):
        assignments[structure] = labels[offset:offset + len(block)].astype(int)
        offset += len(block)
    return sites, assignments


def calculate_commonality(
    coordinates_by_structure: Mapping[str, np.ndarray],
    sites: Mapping[int, WaterSite],
    site_cutoff: float = 1.5,
    local_density_radius: Optional[float] = 6.0,
) -> dict[str, float]:
    """Calculate the fraction of shared sites occupied by each structure.

    When ``local_density_radius`` is supplied, multiple nearby waters contribute
    a total weight of one, matching the density correction in original WatCon.
    """
    if site_cutoff <= 0:
        raise ValueError("site_cutoff must be positive")
    if not sites:
        return {structure: 0.0 for structure in coordinates_by_structure}
    centers = np.vstack([site.center for site in sites.values()])
    commonality = {}
    for structure, coordinates in coordinates_by_structure.items():
        waters = np.asarray(coordinates, dtype=float).reshape(-1, 3)
        score = 0.0
        for center in centers:
            distances = np.linalg.norm(waters - center, axis=1)
            matching = np.flatnonzero(distances <= site_cutoff)
            if not len(matching):
                continue
            if local_density_radius is None:
                score += 1.0
            else:
                index = int(matching[np.argmin(distances[matching])])
                local_count = max(1, int(np.sum(np.linalg.norm(waters - waters[index], axis=1) <= local_density_radius)))
                score += 1.0 / local_count
        commonality[structure] = score / len(centers)
    return commonality


def _water_position(endpoint) -> Optional[np.ndarray]:
    """A water site's center, or a water's oxygen.

    Contact analysis stores a water's position on ``endpoint.coordinate``;
    a site's center, and positions given as water info, are in its attributes.
    """
    info = endpoint.water_info
    raw = info.get("center", info.get("coordinate", info.get("coordinates")))
    if raw is None:
        raw = endpoint.coordinate
    return None if raw is None else np.asarray(raw, dtype=float).reshape(3)


def _endpoint_site(
    interaction: Interaction,
    endpoint: int,
    sites: Mapping[int, WaterSite],
    site_cutoff: float,
    transform: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[int]:
    water = interaction.endpoint1 if endpoint == 1 else interaction.endpoint2
    direct = water.water_info.get("site_id")
    if direct is not None and int(direct) in sites:
        return int(direct)
    coordinate = _water_position(water)
    if coordinate is None:
        return None
    if not sites:
        return None
    value = coordinate.reshape(1, 3)
    if transform is not None:
        value = transform_coordinates(value, *transform)
    value = value.reshape(3)
    site_ids = list(sites)
    distances = np.asarray([np.linalg.norm(value - sites[site_id].center) for site_id in site_ids])
    nearest = int(np.argmin(distances))
    return site_ids[nearest] if distances[nearest] <= site_cutoff else None


def _matched_residue(residues: Mapping, chain: str, number) -> Optional[tuple]:
    """Reference residue for (chain, number); an unlabelled chain needs a unique number."""
    try:
        number = int(number)
    except (TypeError, ValueError):
        return None
    if chain:
        return residues.get((chain, number))
    found = [reference for (_chain, value), reference in residues.items() if value == number]
    return found[0] if len(found) == 1 else None


def _macro_key(
    interaction: Interaction,
    endpoint: int,
    residues: Optional[Mapping] = None,
    structure: Optional[str] = None,
) -> tuple:
    """Edge endpoint for a non-water residue.

    With ``residues`` (this structure's protein residue → reference residue),
    a protein residue is named by its reference residue. One without a
    reference partner is ``("unaligned", structure, name, number, chain)``,
    so it never matches another structure's residue.
    """
    value = interaction.endpoint1 if endpoint == 1 else interaction.endpoint2
    if residues is not None and value.kind == MoleculeKind.PROTEIN:
        matched = _matched_residue(residues, value.chain, value.number)
        if matched is None:
            return ("unaligned", structure, value.name, value.number, value.chain)
        name, number, chain = matched
        return ("residue", name, number, chain)
    return ("residue", value.name, value.number, value.chain)


def conserved_edge_scores(
    interactions_by_structure: Mapping[str, Sequence[Interaction]],
    sites: Mapping[int, WaterSite],
    site_cutoff: float = 1.5,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
    residue_maps: Optional[Mapping[str, Mapping]] = None,
) -> dict[tuple, float]:
    """Score residue-site and site-site edges across structures.

    ``residue_maps`` gives, per structure, protein residue (chain, number) →
    reference residue (name, number, chain), for example from
    ``Superposition.residues`` (:func:`~kinship.alignment.superposition.superpose`). Those
    residues are then compared by their reference residue, so homologs and
    point mutants share edges. A structure without a map (the reference)
    keeps its own residues. Without ``residue_maps``, residues are compared
    by name, number and chain.
    """
    counts: Counter = Counter()
    for structure, interactions in interactions_by_structure.items():
        transform = transforms.get(structure) if transforms else None
        residues = residue_maps.get(structure) if residue_maps else None
        observed = set()
        for interaction in interactions:
            first_water = interaction.endpoint1.is_water
            second_water = interaction.endpoint2.is_water
            if not first_water and not second_water:
                continue
            first = (
                ("site", _endpoint_site(interaction, 1, sites, site_cutoff, transform))
                if first_water
                else _macro_key(interaction, 1, residues, structure)
            )
            second = (
                ("site", _endpoint_site(interaction, 2, sites, site_cutoff, transform))
                if second_water
                else _macro_key(interaction, 2, residues, structure)
            )
            if first[-1] is None or second[-1] is None:
                continue
            observed.add(tuple(sorted((first, second), key=str)) + (interaction.interaction_type.to_string(),))
        counts.update(observed)
    denominator = max(1, len(interactions_by_structure))
    return {edge: count / denominator for edge, count in counts.items()}


def analyze_conservation(
    coordinates_by_structure: Mapping[str, np.ndarray],
    interactions_by_structure: Optional[Mapping[str, Sequence[Interaction]]] = None,
    *,
    site_cutoff: float = 1.5,
    min_conservation: float = 0.5,
    local_density_radius: Optional[float] = 6.0,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
    min_samples: int = 10,
    residue_maps: Optional[Mapping[str, Mapping]] = None,
) -> WaterCommonalityResult:
    """Run shared-site, commonality, and conserved-edge analysis.

    ``residue_maps`` is passed to :func:`conserved_edge_scores`.
    """
    if not 0 <= min_conservation <= 1:
        raise ValueError("min_conservation must be between zero and one")
    sites, assignments = build_shared_sites(
        coordinates_by_structure, site_cutoff, transforms, min_samples=min_samples
    )
    transformed = {
        name: transform_coordinates(values, *(transforms[name] if transforms and name in transforms else (None, None)))
        for name, values in coordinates_by_structure.items()
    }
    commonality = calculate_commonality(transformed, sites, site_cutoff, local_density_radius)
    site_conservation = {site_id: site.occupancy for site_id, site in sites.items()}
    edge_conservation = conserved_edge_scores(
        interactions_by_structure or {}, sites, site_cutoff, transforms, residue_maps
    )
    conserved_edges = tuple(
        edge for edge, score in edge_conservation.items() if score >= min_conservation
    )
    return WaterCommonalityResult(
        sites=sites,
        commonality=commonality,
        site_conservation=site_conservation,
        edge_conservation=edge_conservation,
        conserved_edges=conserved_edges,
        metadata={
            "site_cutoff": site_cutoff,
            "min_conservation": min_conservation,
            "local_density_radius": local_density_radius,
            "residue_matching": "reference" if residue_maps else "identity",
            "assignments": {name: values.tolist() for name, values in assignments.items()},
        },
    )


def water_coordinates_from_interactions(
    interactions_by_structure: Mapping[str, Sequence[Interaction]],
) -> dict[str, np.ndarray]:
    """Per structure, the unique coordinates of the waters in its contacts."""
    result: dict[str, np.ndarray] = {}
    for structure, interactions in interactions_by_structure.items():
        values = []
        for interaction in interactions:
            for endpoint in (interaction.endpoint1, interaction.endpoint2):
                if not endpoint.is_water:
                    continue
                coordinate = _water_position(endpoint)
                if coordinate is not None:
                    values.append(coordinate)
        coordinates = np.asarray(values, dtype=float).reshape(-1, 3)
        result[structure] = np.unique(coordinates, axis=0) if len(coordinates) else coordinates
    return result


def spatial_conservation(
    interactions_by_structure: Mapping[str, Sequence[Interaction]],
    topologies: Optional[Mapping[str, Optional[str]]] = None,
    *,
    coordinates_by_structure: Optional[Mapping[str, np.ndarray]] = None,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
    match_residues: bool = True,
    site_cutoff: float = 1.5,
    min_conservation: float = 0.5,
    local_density_radius: Optional[float] = 6.0,
    min_samples: int = 10,
) -> WaterCommonalityResult:
    """Shared water sites and conserved water edges across structures.

    Water coordinates are ``coordinates_by_structure``, or the waters in each
    structure's contacts. Structures with a file in ``topologies`` are
    superposed onto the first of them (:func:`~kinship.alignment.superposition.superpose`)
    unless ``transforms`` is given; pass ``transforms={}`` for coordinates
    already in one frame. With ``match_residues``, a protein residue in a
    residue–water edge is named by the reference residue it pairs with in
    that superposition, so homologs and point mutants share edges.
    """
    coordinates = dict(
        coordinates_by_structure
        if coordinates_by_structure is not None
        else water_coordinates_from_interactions(interactions_by_structure)
    )
    framed = [structure for structure in coordinates if (topologies or {}).get(structure)]
    placements = {}
    if len(framed) >= 2 and (transforms is None or match_residues):
        reference = topologies[framed[0]]
        placements = {structure: superpose(reference, topologies[structure]) for structure in framed[1:]}
    if transforms is None:
        transforms = {structure: (placed.rotation, placed.translation) for structure, placed in placements.items()}
    residue_maps = (
        {structure: placed.residues for structure, placed in placements.items()}
        if match_residues and placements
        else None
    )
    return analyze_conservation(
        coordinates,
        {
            structure: interactions
            for structure, interactions in interactions_by_structure.items()
            if structure in coordinates
        },
        site_cutoff=site_cutoff,
        min_conservation=min_conservation,
        local_density_radius=local_density_radius,
        transforms=transforms or None,
        min_samples=min_samples,
        residue_maps=residue_maps,
    )
