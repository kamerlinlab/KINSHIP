"""Per-frame residue indexing, scoring, and geometric detector checks."""

from kinship.contacts.constants import (
    AROMATIC_RESIDUES,
    CATIONIC_RESIDUES,
)
from kinship.contacts.fast.hits import KIND_CATPI, KIND_PIPI
from kinship.contacts.fast.pairs import score_residue_pairs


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
    from kinship.contacts.constants import WATER_CONTACT_ID_BASE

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
):
    """Record this frame's distance-based contacts without storing other frames."""
    pair_first, pair_second, pair_scores, pair_minima = score_residue_pairs(
        positions,
        atom_resids,
        protein_resids,
        min_sequence_separation,
        scorer,
    )
    frame_scores.clear()
    frame_minima.clear()
    for index in range(pair_first.shape[0]):
        pair = (int(pair_first[index]), int(pair_second[index]))
        frame_scores[pair] = float(pair_scores[index])
        frame_minima[pair] = float(pair_minima[index])


def detect_frame_geometry(
    *,
    universe,
    pipi_candidates,
    pipi_detector,
    catpi_candidates,
    catpi_detector,
    hits,
):
    """Record this frame's pi-pi and cation-pi detections."""
    if pipi_detector:
        for pair in pipi_candidates:
            if pipi_detector.detect(*pair, universe):
                hits.add(KIND_PIPI, pair, 1.0)
    if catpi_detector:
        for pair in catpi_candidates:
            if catpi_detector.detect(*pair, universe):
                hits.add(KIND_CATPI, pair, 1.0)
