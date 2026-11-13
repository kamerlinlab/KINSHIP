"""Superposition: the one least-squares fit used for structures and frames.

:func:`fit` is the rotation and translation for two coordinate sets.
:func:`superpose` pairs the CA atoms of two structure files and fits them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from kinship.alignment.sequence_utils import THREE_TO_ONE


# Residue numbers are trusted to name the same residue in two structures when
# the residue type agrees at this fraction of the shared numbers: the same
# protein, allowing point mutations and missing residues. Homologs share
# numbers without sharing residues, so they are paired by sequence alignment.
SAME_NUMBERING_IDENTITY = 0.9


def fit(reference_xyz, mobile_xyz) -> Tuple[np.ndarray, np.ndarray]:
    """(rotation, translation) placing ``mobile_xyz`` on ``reference_xyz``.

    Least-squares fit of equal-length coordinate sets. Apply with
    ``xyz @ rotation + translation``.
    """
    from MDAnalysis.analysis.align import rotation_matrix

    reference = np.asarray(reference_xyz, dtype=float)
    mobile = np.asarray(mobile_xyz, dtype=float)
    reference_center = reference.mean(axis=0)
    mobile_center = mobile.mean(axis=0)
    rotation_left, _rmsd = rotation_matrix(mobile - mobile_center, reference - reference_center)
    rotation = np.asarray(rotation_left, dtype=float).T
    return rotation, reference_center - mobile_center @ rotation


@dataclass(frozen=True)
class Superposition:
    """How a mobile structure sits on a reference.

    ``residues`` maps each paired mobile protein residue ``(chain, number)``
    to its reference partner ``(name, number, chain)``.
    """

    rotation: np.ndarray
    translation: np.ndarray
    residues: Dict[Tuple[str, int], Tuple[str, int, str]] = field(default_factory=dict)

    def apply(self, xyz) -> np.ndarray:
        return np.asarray(xyz, dtype=float) @ self.rotation + self.translation


def superpose(
    reference_topology: str,
    mobile_topology: str,
    residue_pairs: Optional[Iterable] = None,
) -> Superposition:
    """Fit the CA atoms of ``mobile_topology`` onto ``reference_topology``.

    Without ``residue_pairs``, residues are paired by chain and number, then
    by number alone, when the structures share numbering (see
    ``SAME_NUMBERING_IDENTITY``); otherwise by sequence alignment.

    ``residue_pairs`` gives the pairing instead, as (reference residue,
    mobile residue), for example residues on the same MSA column. A residue
    is a (chain, number) tuple, or a number alone, which picks the first
    chain with that number. Pairs without a CA in either structure are
    skipped.

    Files without chain IDs are labelled the way contact analysis labels
    them, so residue keys match contact endpoints.
    """
    reference = _labelled_universe(reference_topology)
    mobile = _labelled_universe(mobile_topology)
    if residue_pairs is None:
        reference_ca, mobile_ca = _match_ca_atoms(reference, mobile)
    else:
        reference_ca, mobile_ca = _ca_atoms_for_pairs(reference, mobile, residue_pairs)
    rotation, translation = fit(reference_ca.positions, mobile_ca.positions)
    residues = {
        (_chain(atom), int(atom.resid)): (str(partner.resname), int(partner.resid), _chain(partner))
        for partner, atom in zip(reference_ca, mobile_ca)
    }
    return Superposition(rotation, translation, residues)


def _labelled_universe(path):
    from kinship.preparation.prep_topology import labelled_universe

    return labelled_universe(path)


def _chain(atom) -> str:
    from kinship.preparation.prep_topology import chain_id_of_atom

    return chain_id_of_atom(atom)


def _protein_ca(universe):
    from kinship.contacts.selections import protein_selection

    return universe.select_atoms(f"{protein_selection()} and name CA")


def _pairs_by_number(ref_keys, ref_sequence, mobile_keys, mobile_sequence):
    """Index pairs of residues with the same key, or None if numbering is not shared.

    Shared numbering needs at least 3 common keys and the same one-letter
    residue type at ``SAME_NUMBERING_IDENTITY`` of them.
    """
    mobile_index = {}
    for index, key in enumerate(mobile_keys):
        mobile_index.setdefault(key, index)
    pairs, seen = [], set()
    for index, key in enumerate(ref_keys):
        if key in mobile_index and key not in seen:
            seen.add(key)
            pairs.append((index, mobile_index[key]))
    if len(pairs) < 3:
        return None
    same = sum(ref_sequence[i] == mobile_sequence[j] for i, j in pairs)
    if same < SAME_NUMBERING_IDENTITY * len(pairs):
        return None
    return pairs


def _match_ca_atoms(reference, mobile):
    """Equal-length CA AtomGroups of corresponding residues."""
    from kinship.alignment.msa import pairwise_index_pairs

    ref_ca = _protein_ca(reference)
    mobile_ca = _protein_ca(mobile)
    if len(ref_ca) == 0 or len(mobile_ca) == 0:
        raise ValueError("Both structures need protein CA atoms for superposition")

    ref_seq = "".join(THREE_TO_ONE.get(atom.resname.upper(), "X") for atom in ref_ca)
    mobile_seq = "".join(THREE_TO_ONE.get(atom.resname.upper(), "X") for atom in mobile_ca)

    def keys(atoms, with_chain: bool):
        return [(_chain(atom), int(atom.resid)) if with_chain else int(atom.resid) for atom in atoms]

    for with_chain in (True, False):
        pairs = _pairs_by_number(
            keys(ref_ca, with_chain), ref_seq, keys(mobile_ca, with_chain), mobile_seq
        )
        if pairs:
            break
    else:
        pairs = pairwise_index_pairs(ref_seq, mobile_seq)
    if len(pairs) < 3:
        raise ValueError("Could not match at least 3 CA atoms between structures")
    return ref_ca[[i for i, _ in pairs]], mobile_ca[[j for _, j in pairs]]


def _ca_atoms_for_pairs(reference, mobile, residue_pairs):
    """Equal-length CA AtomGroups for the given (reference, mobile) residue pairs."""

    def by_residue(universe):
        atoms = _protein_ca(universe)
        found = {}
        for index, atom in enumerate(atoms):
            found.setdefault((_chain(atom), int(atom.resid)), index)
            found.setdefault((None, int(atom.resid)), index)
        return atoms, found

    def key(residue):
        if isinstance(residue, tuple):
            chain, number = residue
            return (chain or None, int(number))
        return (None, int(residue))

    ref_ca, ref_index = by_residue(reference)
    mobile_ca, mobile_index = by_residue(mobile)
    pairs = [
        (ref_index[key(first)], mobile_index[key(second)])
        for first, second in residue_pairs
        if key(first) in ref_index and key(second) in mobile_index
    ]
    if len(pairs) < 3:
        raise ValueError("Could not match at least 3 CA atoms between structures")
    return ref_ca[[i for i, _ in pairs]], mobile_ca[[j for _, j in pairs]]
