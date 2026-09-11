"""Spatial conservation and commonality analysis for water sites."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from kinship.contacts.detectors.base import Interaction
from kinship.watcon.analysis import is_water_name
from kinship.watcon.models import WaterCommonalityResult, WaterSite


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
    cutoff: float = 1.5,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
    min_samples: int = 10,
) -> tuple[dict[int, WaterSite], dict[str, np.ndarray]]:
    """Cluster waters from every structure together with HDBSCAN."""
    from kinship.watcon.watcon_clustering import cluster_sites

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
    labels = cluster_sites(
        combined,
        method="hdbscan",
        min_samples=min_samples,
        eps=cutoff,
    ).assignments
    n_structures = len(coordinates_by_structure)
    name_values = np.asarray(names, dtype=object)
    sites: dict[int, WaterSite] = {}
    for site_id in np.unique(labels):
        if int(site_id) == -1:
            continue
        mask = labels == site_id
        members = combined[mask]
        center = members.mean(axis=0)
        radii = np.linalg.norm(members - center, axis=1)
        represented = tuple(sorted(set(name_values[mask])))
        sites[int(site_id)] = WaterSite(
            site_id=int(site_id),
            center=center,
            occupancy=len(represented) / n_structures,
            radius=float(radii.max(initial=0.0)),
            spread=np.std(members, axis=0),
            metadata={"structures": represented, "size": len(members)},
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
    cutoff: float = 1.5,
    local_density_radius: Optional[float] = 3.0,
) -> dict[str, float]:
    """Calculate the fraction of shared sites occupied by each structure.

    When ``local_density_radius`` is supplied, multiple nearby waters contribute
    a total weight of one, matching the density correction in original WatCon.
    """
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if not sites:
        return {structure: 0.0 for structure in coordinates_by_structure}
    centers = np.vstack([site.center for site in sites.values()])
    commonality = {}
    for structure, coordinates in coordinates_by_structure.items():
        waters = np.asarray(coordinates, dtype=float).reshape(-1, 3)
        score = 0.0
        for center in centers:
            distances = np.linalg.norm(waters - center, axis=1)
            matching = np.flatnonzero(distances <= cutoff)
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


def _water_info(interaction: Interaction, endpoint: int) -> Mapping[str, Any]:
    value = interaction.endpoint1 if endpoint == 1 else interaction.endpoint2
    return value.water_info


def _endpoint_site(
    interaction: Interaction,
    endpoint: int,
    sites: Mapping[int, WaterSite],
    cutoff: float,
    transform: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[int]:
    info = _water_info(interaction, endpoint)
    direct = info.get("site_id", info.get("cluster_id"))
    if direct is not None and int(direct) in sites:
        return int(direct)
    coordinate = info.get("center", info.get("coordinate", info.get("coordinates")))
    if coordinate is None:
        return None
    if not sites:
        return None
    value = np.asarray(coordinate, dtype=float).reshape(1, 3)
    if transform is not None:
        value = transform_coordinates(value, *transform)
    value = value.reshape(3)
    site_ids = list(sites)
    distances = np.asarray([np.linalg.norm(value - sites[site_id].center) for site_id in site_ids])
    nearest = int(np.argmin(distances))
    return site_ids[nearest] if distances[nearest] <= cutoff else None


def _macro_key(interaction: Interaction, endpoint: int) -> tuple:
    value = interaction.endpoint1 if endpoint == 1 else interaction.endpoint2
    return ("residue", value.name, value.number, value.chain)


def conserved_edge_scores(
    interactions_by_structure: Mapping[str, Sequence[Interaction]],
    sites: Mapping[int, WaterSite],
    cutoff: float = 1.5,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
) -> dict[tuple, float]:
    """Score residue-site and site-site edges across structures."""
    counts: Counter = Counter()
    for structure, interactions in interactions_by_structure.items():
        transform = transforms.get(structure) if transforms else None
        observed = set()
        for interaction in interactions:
            first_water = interaction.endpoint1.is_water
            second_water = interaction.endpoint2.is_water
            if not first_water and not second_water:
                continue
            first = (
                ("site", _endpoint_site(interaction, 1, sites, cutoff, transform))
                if first_water
                else _macro_key(interaction, 1)
            )
            second = (
                ("site", _endpoint_site(interaction, 2, sites, cutoff, transform))
                if second_water
                else _macro_key(interaction, 2)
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
    cutoff: float = 1.5,
    min_conservation: float = 0.5,
    local_density_radius: Optional[float] = 6.0,
    transforms: Optional[Mapping[str, tuple[np.ndarray, np.ndarray]]] = None,
    min_samples: int = 10,
) -> WaterCommonalityResult:
    """Run shared-site, commonality, and conserved-edge analysis."""
    if not 0 <= min_conservation <= 1:
        raise ValueError("min_conservation must be between zero and one")
    sites, assignments = build_shared_sites(
        coordinates_by_structure, cutoff, transforms, min_samples=min_samples
    )
    transformed = {
        name: transform_coordinates(values, *(transforms[name] if transforms and name in transforms else (None, None)))
        for name, values in coordinates_by_structure.items()
    }
    commonality = calculate_commonality(transformed, sites, cutoff, local_density_radius)
    site_conservation = {site_id: site.occupancy for site_id, site in sites.items()}
    edge_conservation = conserved_edge_scores(
        interactions_by_structure or {}, sites, cutoff, transforms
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
            "cutoff": cutoff,
            "min_conservation": min_conservation,
            "local_density_radius": local_density_radius,
            "assignments": {name: values.tolist() for name, values in assignments.items()},
        },
    )
