"""Per-frame residue indexing, scoring, and geometric detector checks."""

from kinship.chemistry.registry import AROMATIC_RESIDUES, CATIONIC_RESIDUES
from kinship.contacts.fast.hits import KIND_CATPI, KIND_HALOGEN, KIND_METAL, KIND_PIPI
from kinship.contacts.fast.pairs import score_residue_pairs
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
    frame_minima=None,
    metal_ligands=frozenset(),
    metal_detector=None,
    halogen_ligands=frozenset(),
    halogen_detector=None,
):
    """Record this frame's pi-pi, cation-pi, metal, and halogen-bond detections.

    Metal and halogen-bond detectors run only on this frame's contacts
    (``frame_minima``, closest heavy-atom distance by pair) that involve a
    ligand with metal atoms or halogen-bond donors and are close enough. A
    water's only heavy atom is its oxygen, so a water within the metal cutoff
    coordinates the metal; waters are not halogen-bond acceptors.
    """
    if pipi_detector:
        for pair in pipi_candidates:
            if pipi_detector.detect(*pair, universe):
                hits.add(KIND_PIPI, pair, 1.0)
    if catpi_detector:
        for pair in catpi_candidates:
            if catpi_detector.detect(*pair, universe):
                hits.add(KIND_CATPI, pair, 1.0)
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
            and (is_water or metal_detector.detect(*pair, universe))
        ):
            hits.add(KIND_METAL, pair, 1.0)
        if (
            halogen_detector
            and not is_water
            and minimum <= halogen_detector.cutoff
            and (pair[0] in halogen_ligands or pair[1] in halogen_ligands)
            and halogen_detector.detect(*pair, universe)
        ):
            hits.add(KIND_HALOGEN, pair, 1.0)
