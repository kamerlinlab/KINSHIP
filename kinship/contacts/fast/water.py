"""Water contact IDs and density-site remapping."""

import numpy as np

from kinship.core.constants import WATER_CONTACT_ID_BASE
from kinship.water.coordinates import assign_waters_to_sites
from kinship.contacts.fast.hits import KIND_CLUSTERED


def water_atom_contact_ids(atomgroup) -> np.ndarray:
    """Contact IDs for water atoms that cannot collide with a solute resid."""
    return WATER_CONTACT_ID_BASE + np.asarray(atomgroup.resindices, dtype=np.int64)


def remap_frame_contacts_to_sites(
    *,
    water_positions,
    water_resids,
    site_centers,
    cutoff,
    frame_scores,
    frame_distances,
    hits,
    frame_parts=None,
    contributing_waters,
    hbond_pairs,
    clustered_hbond_pairs,
    metal_pairs=(),
    clustered_metal_pairs=None,
):
    """Merge this frame's water contacts into density-site contacts.

    A site–metal contact is metal coordination when a water in the site
    coordinated the metal on some frame (``metal_pairs`` holds this frame's).
    A site contact keeps the parts of its residue (``frame_parts``); the
    site itself has none.
    """
    assignments, _, _ = assign_waters_to_sites(
        water_positions, site_centers, cutoff
    )
    residue_to_site = {
        int(water_resids[index]): int(site_id)
        for index, site_id in enumerate(assignments)
        if site_id != -1
    }
    for pair, score in frame_scores.items():
        if not score:
            continue
        first, second = pair
        mapped_first = residue_to_site.get(int(first), int(first))
        mapped_second = residue_to_site.get(int(second), int(second))
        if mapped_first == mapped_second:
            continue
        first_is_water = int(first) in residue_to_site
        second_is_water = int(second) in residue_to_site
        if not first_is_water and not second_is_water:
            continue
        cluster_pair = tuple(sorted((mapped_first, mapped_second)))
        first_parts, second_parts = (frame_parts or {}).get(pair, (0, 0))
        parts = (0 if first_is_water else first_parts, 0 if second_is_water else second_parts)
        if cluster_pair[0] != mapped_first:
            parts = parts[::-1]
        hits.add(KIND_CLUSTERED, cluster_pair, score, frame_distances.get(pair), parts)
        contributing_waters.setdefault(cluster_pair, set())
        if first_is_water:
            contributing_waters[cluster_pair].add(int(first))
        if second_is_water:
            contributing_waters[cluster_pair].add(int(second))
        if tuple(sorted((int(first), int(second)))) in hbond_pairs:
            clustered_hbond_pairs.add(cluster_pair)
        if clustered_metal_pairs is not None and pair in metal_pairs:
            clustered_metal_pairs.add(cluster_pair)
