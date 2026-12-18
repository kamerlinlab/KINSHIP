"""Shared construction of trajectory ContactResult objects."""

from __future__ import annotations

from dataclasses import replace as dataclass_replace
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from kinship.core.constants import MIN_MEAN_CONTACT_SCORE, WATER_CONTACT_ID_BASE
from kinship.core.contact_result import ContactResult
from kinship.core.interaction import Interaction
from kinship.contacts.fast.classification import classify_fast_pair
from kinship.contacts.fast.hits import unpack_parts
from kinship.contacts.fast.pairs import PART_BITS, part_label
from kinship.chemistry.registry import DISULFIDE_CYSTEINES
from kinship.core.type_bits import (
    TYPE_BITS,
    TYPE_DTYPE,
    TYPES_CHANNEL,
    VDW_BIT,
    summary_type,
    with_vdw_fallback,
)

# Parts of a salt bridge or hydrophobic contact whose trace did not record
# the atoms that formed it (``PairTrace.type_parts``): side chain, as the
# charged and non-polar atoms mostly are; a ligand becomes ``whole`` later.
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


def detailed_type_bits(interactions: Sequence[Interaction], scores: pd.DataFrame) -> pd.DataFrame:
    """The ``"types"`` channel of unmerged detailed rows: each row's own type bit where it is present."""
    values = scores.to_numpy(dtype=float) > 0
    bits = np.zeros(values.shape, dtype=TYPE_DTYPE)
    for column, interaction in enumerate(interactions):
        bits[values[:, column], column] = TYPE_BITS[interaction.interaction_type]
    return pd.DataFrame(bits, index=scores.index, columns=scores.columns)


def vdw_frame_parts(trace, bits):
    """Part bits of each residue OR-ed over the frames whose only type is ``vdw``.

    The detailed path records a van der Waals contact only on frames with no
    more specific type, so its parts come from those frames. None when the
    trace has no per-frame parts or no such frame, so the caller falls back
    to the parts of every frame.
    """
    frame_parts = getattr(trace, "frame_parts", None)
    if frame_parts is None:
        return None
    vdw_only = np.asarray(bits) == VDW_BIT
    if not vdw_only.any():
        return None
    first, second = unpack_parts(np.asarray(frame_parts)[vdw_only])
    first, second = int(np.bitwise_or.reduce(first)), int(np.bitwise_or.reduce(second))
    return (first, second) if first or second else None


def _merged_part(parts) -> str:
    parts = set(parts)
    return parts.pop() if len(parts) == 1 else "wc"


def merge_detailed_by_pair(
    interactions: Sequence[Interaction],
    scores: pd.DataFrame,
    ignore_vdw: bool = False,
):
    """One row per residue pair from detailed rows split by type and part.

    A pair is present on each frame where any of its rows is. Its
    ``"types"`` bits are the types of the rows present on that frame, with
    ``vdw`` only when nothing more specific is. The type is
    ``type_bits.summary_type`` of the bits. Each residue's part comes from
    the rows of that type, as on the fast path: their part when they agree,
    ``wc`` otherwise. The distance is the closest of the rows. Returns
    ``(interactions, scores, type_bits)``.
    """
    values = scores.to_numpy(dtype=float) > 0
    n_frames = values.shape[0]
    groups: dict = {}
    for column, interaction in enumerate(interactions):
        one, other = interaction.endpoint1, interaction.endpoint2
        if repr(one.identity) > repr(other.identity):
            one, other = other, one
        key = (one.identity, other.identity)
        group = groups.setdefault(key, {"endpoints": (one, other), "parts": [], "columns": [], "rows": []})
        group["parts"].append((one.part, other.part))
        group["columns"].append(column)
        group["rows"].append(interaction)

    merged, score_columns, type_columns = [], [], []
    for group in groups.values():
        bits = np.zeros(n_frames, dtype=TYPE_DTYPE)
        for column, interaction in zip(group["columns"], group["rows"]):
            bits[values[:, column]] |= TYPE_BITS[interaction.interaction_type]
        present = bits != 0
        bits = with_vdw_fallback(bits, present)
        first, second = group["endpoints"]
        rows = group["rows"]
        label = summary_type(bits, ignore_vdw) or rows[0].interaction_type
        # Parts of the labelled type's rows only, as the fast path records them.
        label_parts = [parts for parts, row in zip(group["parts"], rows) if row.interaction_type == label]
        label_parts = label_parts or group["parts"]
        distances = [row.distance for row in rows if row.distance]
        merged.append(
            Interaction(
                dataclass_replace(first, part=_merged_part(parts[0] for parts in label_parts)),
                dataclass_replace(second, part=_merged_part(parts[1] for parts in label_parts)),
                label,
                distance=min(distances) if distances else 0.0,
                metadata=dict(rows[0].metadata),
            )
        )
        score_columns.append(present.astype(float))
        type_columns.append(bits)

    order = sorted(range(len(merged)), key=lambda index: merged[index].key.to_token())
    merged = [merged[index] for index in order]
    tokens = [interaction.key.to_token() for interaction in merged]
    shape = (n_frames, 0)
    merged_scores = pd.DataFrame(
        np.column_stack([score_columns[index] for index in order]) if order else np.zeros(shape),
        index=scores.index,
        columns=tokens,
    )
    merged_bits = pd.DataFrame(
        np.column_stack([type_columns[index] for index in order]) if order else np.zeros(shape, dtype=TYPE_DTYPE),
        index=scores.index,
        columns=tokens,
    )
    return merged, merged_scores, merged_bits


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
    min_mean_score=MIN_MEAN_CONTACT_SCORE,
    hbond_frames=None,
    ignore_vdw_in_label=False,
):
    """Contacts, score columns, and per-frame type bits from the per-frame traces.

    A contact whose mean score is below ``min_mean_score`` is left out.

    Each residue pair is one contact. On each frame where it scores or has a
    π–π, cation–π, metal, or halogen-bond detection, its ``"types"`` channel
    holds the bits (``type_bits.TYPE_BITS``) of every type
    found on that frame: an H-bond (``hbond_frames``), a salt bridge or
    hydrophobic contact (the atom-role flags of its trace), and π–π,
    cation–π, metal, or halogen-bond detections; ``vdw`` when none is. With
    binary scoring a detection frame also scores 1, as the detailed path
    counts a contact present when any detector finds it. The
    contact's type is the one that tops the most frames
    (``type_bits.summary_type``, with ``ignore_vdw_in_label``). A trace
    without per-frame flags, or a call without ``hbond_frames``, falls back
    to types found on any frame. A water-site contact keeps one type, from
    its waters on any frame.

    Each residue's part is the part that formed the contact's labelled type
    on any frame, or ``wc`` when several did; the other types keep their
    frames in the ``"types"`` channel but not their parts. The atoms are
    the H-bonding atoms of a hydrogen bond, the
    atoms the detector reports for the four geometric types, the side chain
    for a salt bridge or hydrophobic contact (as the detailed detectors
    report them), and for ``vdw`` the atoms within ``pairs.PART_CUTOFF`` of
    the other residue on frames whose only type is ``vdw``
    (``vdw_frame_parts``). A water site has no parts and keeps the default
    ``sc``.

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

    def legacy_type(res1, res2, res1_name, res2_name):
        """One type for the pair from detections on any frame and residue roles."""
        pair = (res1, res2)
        if pair in metal_pairs:
            return InteractionType.METAL
        if pair in halogen_pairs:
            return InteractionType.HALOGEN_BOND
        if pair in pipi_pairs:
            return InteractionType.PI_PI
        if pair in catpi_pairs:
            return InteractionType.CATION_PI
        return classify_fast_pair(res1, res2, res1_name, res2_name, hbond_map, ligand_chemistry)

    def pair_type_bits(pair, contact_scores, res1_name, res2_name):
        """Per-frame type bits of a solute or individual-water contact."""
        scores = contact_scores.densify(trajectory_length)
        present = np.asarray(scores) > 0
        if contact_scores.flags is None:
            bit = TYPE_BITS[legacy_type(pair[0], pair[1], res1_name, res2_name)]
            return np.where(present, bit, 0).astype(TYPE_DTYPE)
        bits = np.asarray(contact_scores.flags, dtype=TYPE_DTYPE).copy()
        if res1_name.upper() in DISULFIDE_CYSTEINES and res2_name.upper() in DISULFIDE_CYSTEINES:
            # As in the detailed detector, a disulfide is not a hydrophobic contact.
            bits &= ~TYPE_BITS[InteractionType.HYDROPHOBIC]
        hbond_bit = TYPE_BITS[InteractionType.HBOND]
        if hbond_frames is not None:
            frames = hbond_frames.get(pair)
            if frames is not None and len(frames):
                bits[np.asarray(frames, dtype=np.int64)] |= hbond_bit
        elif pair in hbond_map:
            bits |= hbond_bit
        detected = np.zeros(trajectory_length, dtype=bool)
        for int_type, detections in typed_detections.items():
            trace = detections.get(pair)
            if trace is None:
                continue
            if trace.scores is not None:
                frames = np.asarray(trace.scores) > 0
                bits[frames] |= TYPE_BITS[int_type]
                detected |= frames
            else:
                bits[present] |= TYPE_BITS[int_type]
        # A geometric detection marks the pair present, as on the detailed path,
        # even when no heavy atoms are within the contact cutoff (stacked rings).
        bits[~(present | detected)] = 0
        return with_vdw_fallback(bits, present)

    type_columns = []
    binary = getattr(analyzer.scorer, "name", "") == "binary"

    for (res1, res2), contact_scores in scores_for_result.items():
        if not contact_scores.passes(trajectory_length, min_mean_score):
            continue

        res1_name, chain1, coord1, is_water1, number1 = lookup(res1)
        res2_name, chain2, coord2, is_water2, number2 = lookup(res2)
        is_water_cluster1 = res1_name == "WCL"
        is_water_cluster2 = res2_name == "WCL"
        if water_mode == "clustered" and (
            (is_water1 and not is_water_cluster1) or (is_water2 and not is_water_cluster2)
        ):
            continue

        pair = (res1, res2)
        if is_water_cluster1 or is_water_cluster2:
            if pair in metal_pairs or pair in clustered_metal_pairs:
                int_type = InteractionType.METAL
            elif pair in clustered_hbond_pairs:
                int_type = InteractionType.HBOND
            else:
                int_type = InteractionType.VDW
            present = np.asarray(contact_scores.densify(trajectory_length)) > 0
            bits = np.where(present, TYPE_BITS[int_type], 0).astype(TYPE_DTYPE)
        else:
            bits = pair_type_bits(pair, contact_scores, res1_name, res2_name)
            int_type = summary_type(bits, ignore_vdw_in_label) or legacy_type(
                res1, res2, res1_name, res2_name
            )

        if int_type == InteractionType.HBOND:
            if is_water_cluster1 or is_water_cluster2:
                typed_bits = site_hbond_parts(pair, residue_is_first=is_water_cluster2)
            else:
                typed_bits = hbond_parts(pair)
        elif int_type in (InteractionType.SALT_BRIDGE, InteractionType.HYDROPHOBIC):
            # The parts of the atoms that formed it, as the detailed detectors
            # report them; side chain for a trace without them.
            recorded = getattr(contact_scores, "type_parts", (0, 0, 0, 0))
            offset = 0 if int_type == InteractionType.SALT_BRIDGE else 2
            typed_bits = tuple(recorded[offset:offset + 2])
            if not any(typed_bits):
                typed_bits = _ROLE_PARTS
        elif int_type == InteractionType.VDW:
            typed_bits = vdw_frame_parts(contact_scores, bits)
        else:
            typed = typed_detections.get(int_type, {}).get(pair)
            typed_bits = None if typed is None else typed.parts
        res1_part, res2_part = parts_of(pair, typed_bits, contact_scores.parts)

        column = contact_scores.densify(trajectory_length)
        if binary:
            # Binary: present on each frame with a contact or a geometric detection.
            column = np.maximum(column, (bits != 0).astype(column.dtype))
        score_columns.append(column)
        type_columns.append(bits)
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
        return trace is not None and trace.passes(trajectory_length, min_mean_score)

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
            pair_column = pair_scores.densify(trajectory_length)
            score_columns.append(pair_column)
            type_columns.append(
                np.where(np.asarray(pair_column) > 0, TYPE_BITS[int_type], 0).astype(TYPE_DTYPE)
            )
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

    tokens = [interaction.key.to_token() for interaction in interactions]
    types_df = pd.DataFrame(
        np.column_stack(type_columns) if type_columns else np.zeros((trajectory_length, 0), dtype=TYPE_DTYPE),
        columns=tokens,
    )
    return ContactResult(
        interactions=interactions,
        scores=scores_df,
        score_channels={TYPES_CHANNEL: types_df},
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
            "ignore_vdw_in_label": bool(ignore_vdw_in_label),
        },
    )
