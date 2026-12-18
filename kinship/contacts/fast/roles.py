"""Atom roles for per-frame hydrophobic and salt-bridge checks on the fast path.

The roles follow the detailed detectors. Hydrophobic atoms are the side-chain
carbons (not CA or C) of hydrophobic residues and a named ligand's
hydrophobic atoms. Charged atoms are the side-chain atoms of the salt-bridge
tables and a named ligand's charged atoms, plus the C-terminal carboxylate
(O and the ``C_TERMINAL_OXYGENS`` of a residue that has them: OXT, O1/O2,
OC1/OC2, OT1/OT2) and the N of a charged N-terminus (a protein residue with
an ``N_TERMINAL_HYDROGENS`` hydrogen), the main-chain exceptions. Other
main-chain atoms have no role, so a main-chain contact is never hydrophobic
or a salt bridge.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.chemistry.registry import C_TERMINAL_OXYGENS, HYDROPHOBIC_RESIDUES, N_TERMINAL_HYDROGENS
from kinship.core.endpoints import MoleculeKind
from kinship.contacts.detectors.salt_bridge import SB_RES_ATOMS_NEGATIVE, SB_RES_ATOMS_POSITIVE

ROLE_HYDROPHOBIC = 1
ROLE_POSITIVE = 2
ROLE_NEGATIVE = 4

_HYDROPHOBIC_EXCLUDED = ("CA", "C")
_C_TERMINAL = ("O", *sorted(C_TERMINAL_OXYGENS))


def atom_role_bits(atoms, ligand_chemistry: Mapping[int, object] | None = None) -> np.ndarray:
    """Role bits of each atom of ``atoms``; ``ligand_chemistry`` maps ligand residue numbers to roles."""
    ligands = dict(ligand_chemistry or {})
    roles = np.zeros(len(atoms), dtype=np.int64)
    if len(atoms) == 0:
        return roles
    names = np.asarray(atoms.names).astype(str)
    resnames = np.asarray(atoms.resnames).astype(str)
    resids = np.asarray(atoms.resids, dtype=np.int64)
    resindices = np.asarray(atoms.resindices, dtype=np.int64)
    for resindex in np.unique(resindices):
        members = np.flatnonzero(resindices == resindex)
        member_names = names[members]
        chemistry = ligands.get(int(resids[members[0]]))
        if chemistry is not None:
            hydrophobic = np.isin(member_names, list(chemistry.hydrophobic_atoms))
            positive = np.isin(member_names, list(chemistry.positive_atoms))
            negative = np.isin(member_names, list(chemistry.negative_atoms))
        else:
            resname = resnames[members[0]].upper()
            if resname in HYDROPHOBIC_RESIDUES:
                hydrophobic = np.char.startswith(member_names, "C") & ~np.isin(
                    member_names, _HYDROPHOBIC_EXCLUDED
                )
            else:
                hydrophobic = np.zeros(len(members), dtype=bool)
            positive = np.isin(member_names, SB_RES_ATOMS_POSITIVE.get(resname, "").split())
            negative = np.isin(member_names, SB_RES_ATOMS_NEGATIVE.get(resname, "").split())
            if np.isin(member_names, list(C_TERMINAL_OXYGENS)).any():
                negative |= np.isin(member_names, _C_TERMINAL)
            # ``atoms`` may hold heavy atoms only; the hydrogens are on the residue.
            residue_names = np.asarray(atoms.universe.residues[int(resindex)].atoms.names).astype(str)
            if (
                DEFAULT_CHEMISTRY.kind_for(resname) == MoleculeKind.PROTEIN
                and np.isin(residue_names, list(N_TERMINAL_HYDROGENS)).any()
            ):
                positive |= member_names == "N"
        roles[members] = (
            hydrophobic * ROLE_HYDROPHOBIC + positive * ROLE_POSITIVE + negative * ROLE_NEGATIVE
        )
    return roles
