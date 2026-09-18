"""Shared construction of trajectory ContactResult objects."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint


def unique_interactions(frames: Iterable[Iterable[Interaction]]) -> list[Interaction]:
    by_key = {}
    for interactions in frames:
        for interaction in interactions:
            by_key.setdefault(interaction.key, interaction)
    return sorted(by_key.values(), key=lambda value: value.key.to_token())


def presence_matrix(
    frames: Sequence[Sequence[Interaction]],
    interactions: Sequence[Interaction],
) -> pd.DataFrame:
    keys = [interaction.key for interaction in interactions]
    rows = []
    for frame in frames:
        observed = {interaction.key for interaction in frame}
        rows.append([1.0 if key in observed else 0.0 for key in keys])
    return pd.DataFrame(rows, columns=[interaction.key.to_token() for interaction in interactions])


def build_fast_result(
    *,
    analyzer,
    universe,
    source_file,
    first_res,
    last_res,
    n_frames,
    stride,
    trajectory_length,
    include_waters,
    water_mode,
    residue_names,
    protein_resids,
    hbond_map,
    all_contact_scores,
    all_contact_min_dists,
    clustered_contact_scores,
    clustered_contact_min_dists,
    clustered_pair_to_water_resids,
    clustered_hbond_pairs,
    cluster_centers_dict,
    pipi_detections,
    catpi_detections,
    n_jobs=1,
):
    # Use clustered scores for result building if in clustered mode,
    # otherwise use the raw individual scores
    if include_waters and water_mode == "clustered":
        scores_for_result = clustered_contact_scores
        dists_for_result = clustered_contact_min_dists
        # Pre-populate residue_names for all cluster site IDs
        for site_id in cluster_centers_dict.keys():
            residue_names[site_id] = "WCL"
    else:
        scores_for_result = all_contact_scores
        dists_for_result = all_contact_min_dists

    # Convert to labeled contacts with interaction types
    print("Determining interaction types...")
    contact_labels_scores = {}
    interactions = []

    # Track which pairs have pi-pi or cation-pi interactions
    pipi_pairs = set(pipi_detections.keys())
    catpi_pairs = set(catpi_detections.keys())

    for (res1, res2), contact_scores in scores_for_result.items():

        is_water1 = res1 not in protein_resids
        is_water2 = res2 not in protein_resids
         #for (res1, res2), contact_scores in all_contact_scores.items():
        # Filter out negligible interactions
            # When in clustered mode, skip individual water residues (keep only cluster interactions)


        avg_score = contact_scores.mean()
        if avg_score < 0.1:
            continue


        res1_name = residue_names.get(res1, "UNK")
        res2_name = residue_names.get(res2, "UNK")
        is_water_cluster1 = res1_name == "WCL"
        is_water_cluster2 = res2_name == "WCL"
        is_individual_water1 = is_water1 and not is_water_cluster1
        is_individual_water2 = is_water2 and not is_water_cluster2

        # Skip individual water interactions only in clustered mode
        # In individual mode, we want to keep them
        if (is_individual_water1 or is_individual_water2) and water_mode == "clustered":
            continue


        # Determine interaction type (check pi-pi and cation-pi first)
        if (res1, res2) in pipi_pairs:
            int_type = InteractionType.PI_PI
        elif (res1, res2) in catpi_pairs:
            int_type = InteractionType.CATION_PI


        elif is_water_cluster1 or is_water_cluster2:
            int_type = (
                InteractionType.HBOND
                if (res1, res2) in clustered_hbond_pairs
                else InteractionType.VDW
            )
        else:
            int_type = analyzer._determine_interaction_type_fast(
                res1, res2, res1_name, res2_name, hbond_pairs
            )

        if int_type == InteractionType.HBOND:
            if is_water_cluster1 or is_water_cluster2:
                # Find a real water resid that contributed to this cluster pair
                # and use its hbond parts for the protein residue side
                protein_res = res2 if is_water_cluster1 else res1
                water_resids_for_pair = clustered_pair_to_water_resids.get((res1, res2), set())
                res1_part, res2_part = 'sc', 'sc'  
                for w in water_resids_for_pair:
                    real_pair = (min(w, protein_res), max(w, protein_res))
                    if real_pair in hbond_map:
                        parts = hbond_map[real_pair]
                        # Assign parts correctly depending on ordering
                        if protein_res < w:
                            res1_part, res2_part = parts[0], 'sc'
                        else:
                            res1_part, res2_part = 'sc', parts[1]
                        break
            else:
                pair = (min(res1, res2), max(res1, res2))
                res1_part, res2_part = hbond_map.get(pair, ('sc', 'sc'))
        else:
            res1_part, res2_part = 'sc', 'sc'

        # Create contact label
        contact_label = f"{res1_name.upper()}{res1} {res2_name.upper()}{res2} {int_type.to_string()} {res1_part}-{res2_part}"
        contact_labels_scores[contact_label] = contact_scores

        #distances_cur = all_contact_min_dists[(res1, res2)]
        distances_cur = dists_for_result[(res1, res2)]
        min_dist = distances_cur[distances_cur > 0].min()   

        def endpoint_info(resid, resname, is_water):
            if resname == "WCL":
                return {
                    "site_id": int(resid),
                    "center": np.asarray(cluster_centers_dict[resid]).tolist(),
                    "contributing_waters": sorted(
                        clustered_pair_to_water_resids.get((res1, res2), set())
                    ),
                }
            atoms = universe.select_atoms(f"resid {resid}")
            preferred = atoms.select_atoms("name O*") if is_water else atoms.select_atoms("name CA")
            if len(preferred) == 0:
                preferred = atoms.select_atoms("not name H*")
            info = {}
            if len(preferred):
                info["coordinate"] = preferred[0].position.astype(float).tolist()
            if is_water:
                info["water_id"] = int(resid)
            return info

        def endpoint_chain(resid):
            atoms = universe.select_atoms(f"resid {resid}")
            if not len(atoms):
                return ""
            chain_id = getattr(atoms[0], "chainID", "")
            return str(chain_id or "")

        # Create Interaction object
        interaction = Interaction(
            Endpoint.from_residue(
                res1_name.upper(),
                res1,
                chain=endpoint_chain(res1),
                part=res1_part,
                water_info=endpoint_info(res1, res1_name, is_water1),
            ),
            Endpoint.from_residue(
                res2_name.upper(),
                res2,
                chain=endpoint_chain(res2),
                part=res2_part,
                water_info=endpoint_info(res2, res2_name, is_water2),
            ),
            int_type,
            distance=min_dist,
        )
        interactions.append(interaction)

    # Add any pi-pi or cation-pi interactions that weren't caught by distance scoring
    # (in case they have low sigmoid scores but valid geometric interactions)
    for (res1, res2), detection_scores in pipi_detections.items():
        if (res1, res2) not in all_contact_scores or all_contact_scores[(res1, res2)].mean() < 0.1:
            if detection_scores.mean() >= 0.1:  # At least 10% occupancy
                res1_name = residue_names.get(res1, "UNK")
                res2_name = residue_names.get(res2, "UNK")
                contact_label = f"{res1}{res1_name.upper()}-{res2}{res2_name.upper()}_pipi"
                contact_labels_scores[contact_label] = detection_scores
                distances_cur = all_contact_min_dists[(res1, res2)]
                min_dist = distances_cur[distances_cur > 0].min()
                interaction = Interaction(
                    Endpoint.from_residue(res1_name.upper(), res1),
                    Endpoint.from_residue(res2_name.upper(), res2),
                    InteractionType.PI_PI,
                    distance=min_dist,
                )
                interactions.append(interaction)

    for (res1, res2), detection_scores in catpi_detections.items():
        if (res1, res2) not in all_contact_scores or all_contact_scores[(res1, res2)].mean() < 0.1:
            if detection_scores.mean() >= 0.1:  # At least 10% occupancy
                res1_name = residue_names.get(res1, "UNK")
                res2_name = residue_names.get(res2, "UNK")
                contact_label = f"{res1}{res1_name.upper()}-{res2}{res2_name.upper()}_cationpi"
                contact_labels_scores[contact_label] = detection_scores
                distances_cur = all_contact_min_dists[(res1, res2)]
                min_dist = distances_cur[distances_cur > 0].min()   
                interaction = Interaction(
                    Endpoint.from_residue(res1_name.upper(), res1),
                    Endpoint.from_residue(res2_name.upper(), res2),
                    InteractionType.CATION_PI,
                    distance=min_dist,
                )
                interactions.append(interaction)

    scores_df = pd.DataFrame(contact_labels_scores)
    print(f"Found {len(interactions)} contacts (including {len(pipi_pairs)} pi-pi, {len(catpi_pairs)} cation-pi)")

    return ContactResult(
        interactions=interactions,
        scores=scores_df,
        scoring_type=analyzer.scorer.name,
        source_file=source_file,
        metadata={
            "first_res": first_res,
            "last_res": last_res,
            "n_frames": n_frames,
            "stride": stride,
            "frames_analyzed": trajectory_length,
            "method": "fast",
            "water_mode": water_mode if include_waters else None,
            "water_sites": (
                {
                    str(site_id): np.asarray(center).tolist()
                    for site_id, center in cluster_centers_dict.items()
                }
                if include_waters and water_mode == "clustered"
                else {}
            ),
            "pipi_pairs_detected": len(pipi_pairs),
            "catpi_pairs_detected": len(catpi_pairs),
            "n_jobs": n_jobs,
        },
    )

