"""Shared construction of trajectory ContactResult objects."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from kinship.core.constants import MIN_MEAN_CONTACT_SCORE, WATER_CONTACT_ID_BASE
from kinship.core.contact_result import ContactResult
from kinship.core.interaction import Interaction
from kinship.contacts.fast.classification import classify_fast_pair
from kinship.contacts.fast.pairs import PART_BITS, part_label

# Fast salt bridges and hydrophobic contacts are typed from the side-chain
# roles of both residues. The detailed detectors report those charged or
# non-polar atoms, side chain on a protein; a ligand becomes ``whole`` later.
_ROLE_PARTS = (PART_BITS["sc"], PART_BITS["sc"])
from kinship.core.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint


def _residue_table(universe, residue_names, cluster_centers_dict) -> dict:
    """Internal contact id -> (name, chain, coordinate, is_water, topology_resid).

    Scoring keys waters as ``WATER_CONTACT_ID_BASE + resindex`` so a wrapped GRO
    resid cannot merge with the solute. Endpoints and PyMOL need the original
    residue number from the topology.
    """
    table = {}
    for residue in universe.residues:
        topology_resid = int(residue.resid)
        water_id = WATER_CONTACT_ID_BASE + int(residue.resindex)
        is_water = water_id in residue_names
        contact_id = water_id if is_water else topology_resid
        atoms = residue.atoms
        chain = str(getattr(atoms[0], "chainID", "") or "")
        preferred = atoms.select_atoms("name O*" if is_water else "name CA")
        if len(preferred) == 0:
            preferred = atoms.select_atoms("not name H*")
        coordinate = preferred[0].position.astype(float).tolist() if len(preferred) else None
        table[contact_id] = (
            residue_names.get(contact_id, str(residue.resname)),
            chain,
            coordinate,
            is_water,
            topology_resid,
        )
    for site_id, center in (cluster_centers_dict or {}).items():
        table[int(site_id)] = ("WCL", "", np.asarray(center).tolist(), False, int(site_id))
    return table


class ContactPresence:
    """The frames on which each detected contact is present.

    Keeps one representative ``Interaction`` per contact (the first one
    seen) and its frame positions, not every frame's contacts. Blocks of
    frames are recorded separately and combined in frame order.
    """

    def __init__(self) -> None:
        self._first: dict = {}
        self._frames: dict = {}

    def add(self, position: int, interactions: Iterable[Interaction]) -> None:
        """Record the contacts found on analyzed frame ``position``."""
        for interaction in interactions:
            key = interaction.key
            frames = self._frames.get(key)
            if frames is None:
                self._first[key] = interaction
                frames = self._frames[key] = []
            if not frames or frames[-1] != position:
                frames.append(int(position))

    def update(self, later: "ContactPresence") -> None:
        """Add a block of frames that comes after the ones already recorded."""
        for key, frames in later._frames.items():
            if key not in self._frames:
                self._first[key] = later._first[key]
                self._frames[key] = []
            self._frames[key].extend(frames)

    def interactions(self) -> list[Interaction]:
        return sorted(self._first.values(), key=lambda value: value.key.to_token())

    def scores(self, n_frames: int) -> pd.DataFrame:
        """1.0 on each frame where the contact is present, 0.0 elsewhere; one column per contact."""
        interactions = self.interactions()
        matrix = np.zeros((int(n_frames), len(interactions)))
        for column, interaction in enumerate(interactions):
            matrix[self._frames[interaction.key], column] = 1.0
        return pd.DataFrame(matrix, columns=[interaction.key.to_token() for interaction in interactions])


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
    clustered_contact_scores,
    clustered_pair_to_water_resids,
    clustered_hbond_pairs,
    cluster_centers_dict,
    pipi_detections,
    catpi_detections,
    metal_detections=None,
    halogen_detections=None,
    clustered_metal_pairs=frozenset(),
    n_jobs=1,
    ligand_chemistry=None,
    water_contacts_only=False,
):
    """Contacts and score columns from the per-frame traces.

    A pair with a contact score takes one type: metal coordination, halogen
    bond, π–π, or cation–π (checked in that order) when detected on any
    frame, and otherwise a type from residue roles.

    Each residue's part is the part that formed the contact on any frame, or
    ``wc`` when several did: the H-bonding atoms of a hydrogen bond, the
    atoms the detector reports for the four geometric types, the side chain
    for a salt bridge or hydrophobic contact (as the detailed detectors
    report them), and for ``vdw`` the atoms within ``pairs.PART_CUTOFF`` of
    the other residue. A water site has no parts and keeps the default ``sc``.

    Solute–solute contacts (between residues in ``protein_resids``, the
    analyzed protein, nucleic acid, and named ligands) are kept in both water
    modes unless ``water_contacts_only``. In clustered mode, water contacts
    are those with water sites; in individual mode, with each water.
    Aromatic contacts are kept only between analyzed solute residues, so an
    active region limits them too.
    """
    solute_ids = {int(resid) for resid in np.asarray(protein_resids).ravel()}

    def solute_pair(pair):
        return pair[0] in solute_ids and pair[1] in solute_ids

    if include_waters and water_mode == "clustered":
        # Solute–solute traces are on the residue table; water traces are on sites.
        scores_for_result = {
            **{pair: trace for pair, trace in all_contact_scores.items() if solute_pair(pair)},
            **clustered_contact_scores,
        }
        for site_id in cluster_centers_dict.keys():
            residue_names[site_id] = "WCL"
    else:
        scores_for_result = all_contact_scores
    if water_contacts_only:
        scores_for_result = {
            pair: trace for pair, trace in scores_for_result.items() if not solute_pair(pair)
        }

    print("Determining interaction types...")
    # One score column per interaction, in the same order.
    score_columns = []
    interactions = []
    records = _residue_table(universe, residue_names, cluster_centers_dict)
    metal_detections = metal_detections or {}
    halogen_detections = halogen_detections or {}
    metal_pairs = set(metal_detections.keys())
    halogen_pairs = set(halogen_detections.keys())
    pipi_pairs = set(pipi_detections.keys())
    catpi_pairs = set(catpi_detections.keys())

    def lookup(contact_id):
        name, chain, coordinate, is_water, topology_resid = records.get(
            int(contact_id),
            (
                residue_names.get(contact_id, "UNK"),
                "",
                None,
                int(contact_id) not in solute_ids,
                int(contact_id),
            ),
        )
        return name, chain, coordinate, is_water, int(topology_resid)

    def topology_resids(contact_ids):
        return sorted({lookup(contact_id)[4] for contact_id in contact_ids})

    def endpoint_info(contact_id, name, is_water, coordinate, topology_resid, pair):
        if name == "WCL":
            return {
                "site_id": int(contact_id),
                "center": np.asarray(cluster_centers_dict[contact_id]).tolist(),
                "contributing_waters": topology_resids(
                    clustered_pair_to_water_resids.get(pair, set())
                ),
            }
        info = {}
        if coordinate is not None:
            info["coordinate"] = coordinate
        if is_water:
            info["water_id"] = int(topology_resid)
        return info

    def parts_of(pair, *bit_sources):
        """Part label of each residue: from the first source with bits for it."""
        labels = []
        for side in (0, 1):
            label = None
            for bits in bit_sources:
                label = part_label(bits[side]) if bits is not None else None
                if label is not None:
                    break
            labels.append(label or "sc")
        return tuple(labels)

    def hbond_parts(pair):
        bits = hbond_map.get((min(pair), max(pair)))
        if bits is None or pair[0] <= pair[1]:
            return bits
        return bits[::-1]

    def site_hbond_parts(pair, residue_is_first):
        """H-bond part bits of a site contact's residue, over the site's waters."""
        residue = pair[0] if residue_is_first else pair[1]
        bits = 0
        for water in clustered_pair_to_water_resids.get(pair, set()):
            water_bits = hbond_parts((residue, water))
            if water_bits is not None:
                bits |= water_bits[0]
        return (bits, 0) if residue_is_first else (0, bits)

    typed_detections = {
        InteractionType.METAL: metal_detections,
        InteractionType.HALOGEN_BOND: halogen_detections,
        InteractionType.PI_PI: pipi_detections,
        InteractionType.CATION_PI: catpi_detections,
    }

    for (res1, res2), contact_scores in scores_for_result.items():
        avg_score = contact_scores.mean(trajectory_length)
        if avg_score < MIN_MEAN_CONTACT_SCORE:
            continue

        res1_name, chain1, coord1, is_water1, number1 = lookup(res1)
        res2_name, chain2, coord2, is_water2, number2 = lookup(res2)
        is_water_cluster1 = res1_name == "WCL"
        is_water_cluster2 = res2_name == "WCL"
        if water_mode == "clustered" and (
            (is_water1 and not is_water_cluster1) or (is_water2 and not is_water_cluster2)
        ):
            continue

        if (res1, res2) in metal_pairs:
            int_type = InteractionType.METAL
        elif (res1, res2) in halogen_pairs:
            int_type = InteractionType.HALOGEN_BOND
        elif (res1, res2) in pipi_pairs:
            int_type = InteractionType.PI_PI
        elif (res1, res2) in catpi_pairs:
            int_type = InteractionType.CATION_PI
        elif is_water_cluster1 or is_water_cluster2:
            if (res1, res2) in clustered_metal_pairs:
                int_type = InteractionType.METAL
            elif (res1, res2) in clustered_hbond_pairs:
                int_type = InteractionType.HBOND
            else:
                int_type = InteractionType.VDW
        else:
            int_type = classify_fast_pair(
                res1, res2, res1_name, res2_name, hbond_map, ligand_chemistry
            )

        pair = (res1, res2)
        if int_type == InteractionType.HBOND:
            if is_water_cluster1 or is_water_cluster2:
                typed_bits = site_hbond_parts(pair, residue_is_first=is_water_cluster2)
            else:
                typed_bits = hbond_parts(pair)
        elif int_type in (InteractionType.SALT_BRIDGE, InteractionType.HYDROPHOBIC):
            typed_bits = _ROLE_PARTS
        else:
            typed = typed_detections.get(int_type, {}).get(pair)
            typed_bits = None if typed is None else typed.parts
        res1_part, res2_part = parts_of(pair, typed_bits, contact_scores.parts)

        score_columns.append(contact_scores.densify(trajectory_length))
        interactions.append(
            Interaction(
                Endpoint.from_residue(
                    res1_name,
                    number1,
                    chain=chain1,
                    part=res1_part,
                    water_info=endpoint_info(res1, res1_name, is_water1, coord1, number1, pair),
                ),
                Endpoint.from_residue(
                    res2_name,
                    number2,
                    chain=chain2,
                    part=res2_part,
                    water_info=endpoint_info(res2, res2_name, is_water2, coord2, number2, pair),
                ),
                int_type,
                distance=contact_scores.minimum_distance(),
            )
        )

    def strong(trace):
        return trace is not None and trace.mean(trajectory_length) >= MIN_MEAN_CONTACT_SCORE

    def add_geometry_only(detections, int_type):
        """Add geometric contacts the loop above did not.

        That loop already added every detected pair with a strong contact
        score. A pair detected by geometry alone is added here, when both
        residues are analyzed solute residues.
        """
        for (res1, res2), detection_scores in detections.items():
            pair = (res1, res2)
            if water_contacts_only or not solute_pair(pair):
                continue
            if strong(scores_for_result.get(pair)):
                continue
            score_trace = all_contact_scores.get(pair)
            if strong(score_trace):
                pair_scores = score_trace
            elif strong(detection_scores):
                pair_scores = detection_scores
            else:
                continue
            res1_name, chain1, coord1, is_water1, number1 = lookup(res1)
            res2_name, chain2, coord2, is_water2, number2 = lookup(res2)
            res1_part, res2_part = parts_of(
                pair, detection_scores.parts, None if score_trace is None else score_trace.parts
            )
            score_columns.append(pair_scores.densify(trajectory_length))
            interactions.append(
                Interaction(
                    Endpoint.from_residue(
                        res1_name,
                        number1,
                        chain=chain1,
                        part=res1_part,
                        water_info=endpoint_info(res1, res1_name, is_water1, coord1, number1, pair),
                    ),
                    Endpoint.from_residue(
                        res2_name,
                        number2,
                        chain=chain2,
                        part=res2_part,
                        water_info=endpoint_info(res2, res2_name, is_water2, coord2, number2, pair),
                    ),
                    int_type,
                    distance=0.0 if score_trace is None else score_trace.minimum_distance(),
                )
            )

    add_geometry_only(metal_detections, InteractionType.METAL)
    add_geometry_only(halogen_detections, InteractionType.HALOGEN_BOND)
    add_geometry_only(pipi_detections, InteractionType.PI_PI)
    add_geometry_only(catpi_detections, InteractionType.CATION_PI)

    scores_df = pd.DataFrame(
        {interaction.key.to_token(): column for interaction, column in zip(interactions, score_columns)},
        columns=[interaction.key.to_token() for interaction in interactions],
    )
    n_pipi = sum(item.interaction_type == InteractionType.PI_PI for item in interactions)
    n_catpi = sum(item.interaction_type == InteractionType.CATION_PI for item in interactions)
    n_metal = sum(item.interaction_type == InteractionType.METAL for item in interactions)
    n_halogen = sum(item.interaction_type == InteractionType.HALOGEN_BOND for item in interactions)
    print(
        f"Found {len(interactions)} contacts (including {n_pipi} pi-pi, {n_catpi} cation-pi, "
        f"{n_metal} metal, {n_halogen} halogen-bond)",
    )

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
            "metal_pairs_detected": len(metal_pairs),
            "halogen_pairs_detected": len(halogen_pairs),
            "n_jobs": n_jobs,
        },
    )
