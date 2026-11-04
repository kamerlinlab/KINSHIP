"""Refuse coordinates where a molecule is split across the periodic box.

Contact distances are measured without periodic images, so every molecule
must be whole on every analyzed frame. A residue split across the box, or
two neighbors in a chain on opposite sides of it, are more than half the
shortest box edge apart. No residue and no peptide or phosphodiester link
is that long, so that distance is taken as a split.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

_FIX = (
    "Make molecules whole before analysis, for example with "
    "`gmx trjconv -pbc mol -center`, cpptraj `autoimage`, or the MDAnalysis "
    "`transformations.unwrap` transformation."
)


def _half_box(universe) -> Optional[float]:
    dimensions = universe.dimensions
    if dimensions is None:
        return None
    lengths = np.asarray(dimensions[:3], dtype=float)
    if not np.all(lengths > 0):
        return None
    return 0.5 * float(lengths.min())


def _chain_ids(atoms) -> np.ndarray:
    if hasattr(atoms, "chainIDs"):
        return np.asarray(atoms.chainIDs)
    return np.asarray(atoms.segids)


class WholeMoleculeCheck:
    """Precomputed groups for checking that molecules are whole on each frame.

    ``atoms`` is every atom whose residues are analyzed. Whole residues are
    checked, so split hydrogens are found too.
    """

    def __init__(self, atoms):
        self.universe = atoms.universe
        self.atoms = atoms.residues.atoms
        resindices = self.atoms.resindices
        residues, self._first = np.unique(resindices, return_index=True)
        self._residue_of = np.searchsorted(residues, resindices)
        from kinship.contacts.selections import macromolecule_selection

        links = self.atoms.select_atoms(f"{macromolecule_selection()} and name CA C4'")
        chains = _chain_ids(links)
        resids = links.resids
        linked = (chains[1:] == chains[:-1]) & (resids[1:] - resids[:-1] == 1)
        self._link_first = links[:-1][linked] if len(links) > 1 else links[[]]
        self._link_second = links[1:][linked] if len(links) > 1 else links[[]]

    def __call__(self, frame: Optional[int] = None) -> None:
        half = _half_box(self.universe)
        if half is None or len(self.atoms) == 0:
            return
        positions = self.atoms.positions
        anchors = positions[self._first][self._residue_of]
        spans = np.linalg.norm(positions - anchors, axis=1)
        if np.any(spans > half):
            residue = self.atoms[int(np.argmax(spans))].residue
            self._raise(f"residue {_label(residue)} is split across the periodic box", frame)
        if len(self._link_first):
            gaps = np.linalg.norm(
                self._link_first.positions - self._link_second.positions, axis=1
            )
            if np.any(gaps > half):
                index = int(np.argmax(gaps))
                first = _label(self._link_first[index].residue)
                second = _label(self._link_second[index].residue)
                self._raise(
                    f"residues {first} and {second} are on opposite sides of the periodic box",
                    frame,
                )

    @staticmethod
    def _raise(problem: str, frame: Optional[int]) -> None:
        where = f"Frame {frame}: " if frame is not None else ""
        raise ValueError(f"{where}{problem}. {_FIX}")


def _label(residue) -> str:
    from kinship.contacts.selections import residue_label

    return residue_label(residue)
