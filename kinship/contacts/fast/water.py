"""Water atom-range and density-site remapping helpers."""

import numpy as np

from kinship.watcon import watcon_clustering


def build_individual_water_ranges(
    residue_ranges, water_resids_frame, protein_offset
):
    """Add each water's atom indices to protein residue ranges."""
    frame_ranges = dict(residue_ranges)
    for residue_id in np.unique(water_resids_frame):
        frame_ranges[residue_id] = (
            np.where(water_resids_frame == residue_id)[0] + protein_offset
        )
    return frame_ranges


def build_clustered_water_ranges(
    residue_ranges,
    water_positions,
    water_resids_frame,
    protein_offset,
    site_centroids,
    cutoff,
):
    """Group water atom indices by assigned density site."""
    frame_ranges = dict(residue_ranges)
    assignments, _, _ = watcon_clustering.assign_waters_to_sites(
        water_positions, site_centroids, cutoff
    )
    site_atoms = {}
    for water_index, site_id in enumerate(assignments):
        if site_id == -1:
            continue
        atom_indices = (
            np.where(water_resids_frame == water_resids_frame[water_index])[0]
            + protein_offset
        )
        site_atoms.setdefault(site_id, []).extend(atom_indices.tolist())
    for site_id, atom_indices in site_atoms.items():
        frame_ranges[site_id] = np.asarray(atom_indices)
    return frame_ranges


def remap_frame_contacts_to_sites(
    *,
    frame_index,
    water_positions,
    water_resids,
    site_centers,
    cutoff,
    contact_scores,
    contact_distances,
    clustered_scores,
    clustered_distances,
    contributing_waters,
    hbond_pairs,
    clustered_hbond_pairs,
    zero_trajectory,
):
    """Merge individual-water contacts into density-site contacts."""
    assignments, _, _ = watcon_clustering.assign_waters_to_sites(
        water_positions, site_centers, cutoff
    )
    residue_to_site = {
        int(water_resids[index]): int(site_id)
        for index, site_id in enumerate(assignments)
        if site_id != -1
    }
    for pair, scores in contact_scores.items():
        if scores[frame_index] == 0:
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
        if cluster_pair not in clustered_scores:
            clustered_scores[cluster_pair] = zero_trajectory.copy()
            clustered_distances[cluster_pair] = zero_trajectory.copy()
            contributing_waters[cluster_pair] = set()
        clustered_scores[cluster_pair][frame_index] = max(
            clustered_scores[cluster_pair][frame_index], scores[frame_index]
        )
        clustered_distances[cluster_pair][frame_index] = contact_distances[pair][
            frame_index
        ]
        if first_is_water:
            contributing_waters[cluster_pair].add(int(first))
        if second_is_water:
            contributing_waters[cluster_pair].add(int(second))
        if tuple(sorted((int(first), int(second)))) in hbond_pairs:
            clustered_hbond_pairs.add(cluster_pair)
