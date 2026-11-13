"""Structure-based alignment: residues that superpose share an MSA column.

Each structure is aligned to a reference with CE (Combinatorial Extension;
Shindyalov & Bourne, Protein Eng. 1998) on its CA atoms, using Biopython's
implementation. The pairwise alignments are merged into one
:class:`MultipleSequenceAlignment` around the reference, so contacts are
matched by structural equivalence wherever KIN matches by MSA column.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from kinship.alignment.msa import MultipleSequenceAlignment
from kinship.preparation.prep_topology import chain_id_of_atom, coordinate_file, labelled_universe

# CE defaults, as in Biopython and PyMOL: 8-residue fragments, gaps up to 30.
CE_WINDOW = 8
CE_MAX_GAP = 30
# CE refines the gaps of an alignment this significant (Biopython's default).
CE_OPTIMIZE_Z_SCORE = 3.5

ResidueMap = Mapping[int, Tuple[str, int, str]]


def structure_pairs(
    reference_xyz,
    mobile_xyz,
    window_size: int = CE_WINDOW,
    max_gap: int = CE_MAX_GAP,
) -> List[Tuple[int, int]]:
    """(reference index, mobile index) of residues CE pairs, in sequence order.

    Among CE's longest alignments, the one with the lowest RMSD after
    superposition is kept, and its gaps are refined when its z-score is at
    least ``CE_OPTIMIZE_Z_SCORE``, as Biopython's ``CEAligner`` does.
    """
    from Bio.PDB.cealign import CEAligner, run_cealign

    ce = CEAligner(window_size=window_size, max_gap=max_gap)
    ce.refcoord = [[float(value) for value in xyz] for xyz in reference_xyz]
    ce._coord = [[float(value) for value in xyz] for xyz in mobile_xyz]
    shortest = min(len(ce.refcoord), len(ce._coord))
    if shortest < 2 * window_size:
        raise ValueError(
            f"Structural alignment needs at least {2 * window_size} residues with a CA atom "
            f"in each structure; one has {shortest}"
        )
    alignments = run_cealign(ce.refcoord, ce._coord, window_size, max_gap)
    if not alignments:
        raise ValueError("CE found no structural alignment between the structures")
    ce.rms = float("inf")
    best = None
    for alignment in (item for item in alignments if item.length == alignments[0].length):
        reference_indices, mobile_indices = alignment.path
        ce._superimposer.set(
            np.array([ce.refcoord[i] for i in reference_indices]),
            np.array([ce._coord[j] for j in mobile_indices]),
        )
        ce._superimposer.run()
        if ce._superimposer.rms < ce.rms:
            best = alignment
            ce.rms = ce._superimposer.rms
            ce._rigid_motion = (ce._superimposer.rot, ce._superimposer.tran)
    if best.z_score >= CE_OPTIMIZE_Z_SCORE:
        ce._optimize(best)  # shifts gap ends of best.path in place
    return [(int(i), int(j)) for i, j in zip(*best.path)]


def ca_positions(path: str, residue_map: ResidueMap) -> List[Optional[np.ndarray]]:
    """CA coordinates for each residue of ``residue_map``, in index order; None without a CA."""
    universe = labelled_universe(coordinate_file(path) or path)
    found = {}
    for atom in universe.select_atoms("name CA"):
        found.setdefault((int(atom.resid), chain_id_of_atom(atom)), atom.position.copy())
    return [found.get((int(number), str(chain or ""))) for _, number, chain in
            (residue_map[index] for index in sorted(residue_map))]


def align_structures(
    structures: Mapping[str, Tuple[str, ResidueMap]],
    paths: Mapping[str, str],
    reference: Optional[str] = None,
) -> MultipleSequenceAlignment:
    """One MSA in which residues that CE superposes onto the same reference residue share a column.

    ``structures`` maps each structure ID to its (sequence, residue map), as
    :func:`~kinship.alignment.sequence_utils.sequence_from_topology` returns
    them, and ``paths`` to the file their coordinates are read from. Every
    structure is aligned to ``reference`` (default: the first). A residue
    paired with no reference residue, or without a CA, gets a column of its
    own, so it never matches a residue of another structure.
    """
    names = list(structures)
    reference = reference or names[0]
    if reference not in structures:
        raise ValueError(f"Reference {reference!r} is not one of the structures {names}")
    positions = {name: ca_positions(paths[name], structures[name][1]) for name in names}

    def with_ca(name):
        return [index for index, xyz in enumerate(positions[name]) if xyz is not None]

    reference_ca = with_ca(reference)
    pairs = {}
    for name in names:
        if name == reference:
            continue
        mobile_ca = with_ca(name)
        found = structure_pairs(
            [positions[reference][i] for i in reference_ca],
            [positions[name][j] for j in mobile_ca],
        )
        pairs[name] = [(reference_ca[i], mobile_ca[j]) for i, j in found]
    return _merge_onto_reference(
        {name: structures[name][0] for name in names}, pairs, reference
    )


def _merge_onto_reference(
    sequences: Mapping[str, str],
    pairs: Mapping[str, Sequence[Tuple[int, int]]],
    reference: str,
) -> MultipleSequenceAlignment:
    """Gapped rows with one column per reference residue plus a column per unpaired residue.

    An unpaired residue goes in the slot just before the reference residue
    of the next pair of its structure (or after the last reference residue),
    in a column no other structure uses.
    """
    length = len(sequences[reference])
    slots: List[List[Tuple[str, int]]] = [[] for _ in range(length + 1)]
    anchored: Dict[str, Dict[int, int]] = {}
    for name, structure_pairs_ in pairs.items():
        ordered = sorted(structure_pairs_)
        anchored[name] = {reference_index: own for reference_index, own in ordered}
        paired_own = {own for _, own in ordered}
        next_pair = 0
        for own in range(len(sequences[name])):
            while next_pair < len(ordered) and ordered[next_pair][1] < own:
                next_pair += 1
            if own in paired_own:
                continue
            slot = ordered[next_pair][0] if next_pair < len(ordered) else length
            slots[slot].append((name, own))

    rows: Dict[str, List[str]] = {name: [] for name in sequences}

    def add_column(letters: Mapping[str, str]) -> None:
        for name in sequences:
            rows[name].append(letters.get(name, "-"))

    for slot in range(length + 1):
        for name, own in slots[slot]:
            add_column({name: sequences[name][own]})
        if slot < length:
            column = {reference: sequences[reference][slot]}
            for name, by_reference in anchored.items():
                if slot in by_reference:
                    column[name] = sequences[name][by_reference[slot]]
            add_column(column)

    aligned = {name: "".join(row) for name, row in rows.items()}
    for name, row in aligned.items():
        if row.replace("-", "") != sequences[name]:
            raise RuntimeError(f"Structure alignment lost residues of {name}")
    return MultipleSequenceAlignment(sequences=aligned, method="structure")
