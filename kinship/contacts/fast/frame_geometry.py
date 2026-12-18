"""Per-frame residue indexing, scoring, and geometric detector checks."""

from kinship.chemistry.registry import AROMATIC_RESIDUES, CATIONIC_RESIDUES
from kinship.contacts.fast.hits import KIND_CATPI, KIND_HALOGEN, KIND_METAL, KIND_PIPI
from kinship.contacts.fast.pairs import PART_BITS, score_residue_pairs
from kinship.core.constants import WATER_CONTACT_ID_BASE


def build_residue_context(
    universe,
    first_res,
    last_res,
    min_sequence_separation,
    water_names=(),
    ligand_chemistry=None,
):
    """Residue names and geometry-detector candidate pairs.

    Waters are stored under unique contact IDs so a wrapped GRO resid cannot
    overwrite a solute name. ``ligand_chemistry`` maps ligand residue numbers
    to their atom roles; a ligand with rings or positive atoms is a candidate
    wherever it is numbered, and sequence separation does not apply to it.
    """
    ligands = dict(ligand_chemistry or {})
    water_set = set(water_names)
    residue_names = {}
    aromatic = set()
    cationic = set()
    for residue in universe.residues:
        name = str(residue.resname)
        if name in water_set:
            residue_names[WATER_CONTACT_ID_BASE + int(residue.resindex)] = name
            continue
        residue_id = int(residue.resid)
        residue_names[residue_id] = name
        chemistry = ligands.get(residue_id)
        if chemistry is not None:
            if chemistry.aromatic_rings:
                aromatic.add(residue_id)
            if chemistry.positive_atoms:
                cationic.add(residue_id)
            continue
        if not (first_res <= residue_id <= last_res):
            continue
        upper = name.upper()
        if upper in AROMATIC_RESIDUES:
            aromatic.add(residue_id)
        if upper in CATIONIC_RESIDUES:
            cationic.add(residue_id)

    def separated(first, second):
        return (
            first in ligands
            or second in ligands
            or abs(second - first) >= min_sequence_separation
        )

    pipi_pairs = {
        (first, second)
        for first in aromatic
        for second in aromatic
        if second > first and separated(first, second)
    }
    catpi_pairs = {
        tuple(sorted((cation, aromatic_residue)))
        for cation in cationic
        for aromatic_residue in aromatic
        if cation != aromatic_residue and separated(cation, aromatic_residue)
    }
    return (
        residue_names,
        aromatic,
        cationic,
        pipi_pairs,
        catpi_pairs,
    )


def score_frame_pairs(
    *,
    positions,
    atom_resids,
    protein_resids,
    min_sequence_separation,
    scorer,
    frame_scores,
    frame_minima,
    frame_parts,
    atom_parts=None,
    frame_flags=None,
    atom_roles=None,
    role_cutoffs=None,
    frame_type_parts=None,
):
    """Record this frame's distance-based contacts without storing other frames.

    ``frame_parts`` gets the part bits of each residue in contact,
    ``frame_flags`` the hydrophobic and salt-bridge type bits found from
    ``atom_roles`` (``role_cutoffs`` is ``(hydrophobic, salt bridge)`` in Å),
    and ``frame_type_parts`` the parts that formed them (``score_residue_pairs``).
    """
    cutoffs = dict(zip(("hydrophobic_cutoff", "salt_bridge_cutoff"), role_cutoffs or ()))
    first, second, scores, minima, first_parts, second_parts, flags, type_parts = score_residue_pairs(
        positions,
        atom_resids,
        protein_resids,
        min_sequence_separation,
        scorer,
        atom_parts,
        atom_roles,
        **cutoffs,
    )
    frame_scores.clear()
    frame_minima.clear()
    frame_parts.clear()
    if frame_flags is not None:
        frame_flags.clear()
    if frame_type_parts is not None:
        frame_type_parts.clear()
    for index in range(first.shape[0]):
        pair = (int(first[index]), int(second[index]))
        frame_scores[pair] = float(scores[index])
        frame_minima[pair] = float(minima[index])
        frame_parts[pair] = (int(first_parts[index]), int(second_parts[index]))
        if frame_flags is not None and flags[index]:
            frame_flags[pair] = int(flags[index])
            if frame_type_parts is not None:
                frame_type_parts[pair] = tuple(int(bits) for bits in type_parts[index])


def detected_parts(interactions, pair):
    """Part bits of each residue of ``pair`` in the detector's interactions."""
    first = second = 0
    for interaction in interactions:
        one, other = interaction.endpoint1, interaction.endpoint2
        if one.number != pair[0]:
            one, other = other, one
        first |= PART_BITS.get(one.part, 0)
        second |= PART_BITS.get(other.part, 0)
    return first, second


def detect_frame_geometry(
    *,
    universe,
    pipi_candidates,
    pipi_detector,
    catpi_candidates,
    catpi_detector,
    hits,
    frame_minima=None,
    metal_ligands=frozenset(),
    metal_detector=None,
    halogen_ligands=frozenset(),
    halogen_detector=None,
):
    """Record this frame's pi-pi, cation-pi, metal, and halogen-bond detections.

    Each detection keeps the parts the detector reports. Metal and halogen-bond detectors run only on this frame's contacts
    (``frame_minima``, closest heavy-atom distance by pair) that involve a
    ligand with metal atoms or halogen-bond donors and are close enough. A
    water's only heavy atom is its oxygen, so a water within the metal cutoff
    coordinates the metal (its parts come from the contact); waters are not
    halogen-bond acceptors.
    """

    def record(kind, pair, found):
        if found:
            hits.add(kind, pair, 1.0, parts=detected_parts(found, pair))

    if pipi_detector:
        for pair in pipi_candidates:
            record(KIND_PIPI, pair, pipi_detector.detect(*pair, universe))
    if catpi_detector:
        for pair in catpi_candidates:
            record(KIND_CATPI, pair, catpi_detector.detect(*pair, universe))
    if not frame_minima or not (
        (metal_detector and metal_ligands) or (halogen_detector and halogen_ligands)
    ):
        return
    for pair, minimum in frame_minima.items():
        is_water = pair[1] >= WATER_CONTACT_ID_BASE
        if (
            metal_detector
            and minimum <= metal_detector.cutoff
            and (pair[0] in metal_ligands or pair[1] in metal_ligands)
        ):
            if is_water:
                hits.add(KIND_METAL, pair, 1.0)
            else:
                record(KIND_METAL, pair, metal_detector.detect(*pair, universe))
        if (
            halogen_detector
            and not is_water
            and minimum <= halogen_detector.cutoff
            and (pair[0] in halogen_ligands or pair[1] in halogen_ligands)
        ):
            record(KIND_HALOGEN, pair, halogen_detector.detect(*pair, universe))
