"""Which molecules a contact analysis includes.

The macromolecule (protein and nucleic acid) is always analyzed. Ligands are
analyzed only when named with ``ligands=``. Waters are analyzed when
``include_waters`` is set, and only those within the water shell of the
macromolecule and named ligands. Ions, cofactors, and any other residue that
is none of these are left out.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Collection, Optional

import numpy as np

from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.core.endpoints import MoleculeKind
from kinship.chemistry import registry
from kinship.core.contact_result import ContactResult

# Residues listed in one warning before the rest are counted.
_MAX_LISTED = 10


def macromolecule_selection() -> str:
    """Protein and nucleic-acid residues: ``protein_selection()`` or ``nucleic_selection()``."""
    return f"({protein_selection()} or {nucleic_selection()})"


def protein_selection() -> str:
    """Protein residues, by MDAnalysis keyword or registry name.

    MDAnalysis's ``protein`` keyword misses registered names such as SEP,
    TPO, and PTR, and every custom residue.
    """
    names = sorted(
        name
        for name, chemistry in DEFAULT_CHEMISTRY.entries.items()
        if chemistry.kind == MoleculeKind.PROTEIN
    )
    return f"(protein or resname {' '.join(names)})"


def nucleic_selection() -> str:
    """Nucleic-acid residues, by registry name only.

    MDAnalysis's ``nucleic`` keyword is not used: a name it knows but the
    registry does not would be analyzed without atom roles. Such a residue
    is left out with a warning instead.
    """
    names = sorted(
        name
        for name, chemistry in DEFAULT_CHEMISTRY.entries.items()
        if chemistry.kind == MoleculeKind.NUCLEIC_ACID
    )
    return f"(resname {' '.join(names)})"


def solute_selection(ligand_selection: Optional[str] = None) -> str:
    """The macromolecule plus the named ligands."""
    macromolecule = macromolecule_selection()
    if not ligand_selection:
        return macromolecule
    return f"({macromolecule} or {ligand_selection})"


def water_shell_selection(
    radius: Optional[float],
    ligand_selection: Optional[str] = None,
) -> Optional[str]:
    """Atoms within ``radius`` Å of any macromolecule or named-ligand atom, or None for no limit."""
    if radius is None:
        return None
    return f"around {float(radius)} {solute_selection(ligand_selection)}"


@dataclass(frozen=True)
class LigandSpec:
    """Ligands named for one analysis.

    ``ligands`` accepts residue names (``["ATP", "MG2"]``), a dict from residue
    name to the label used to compare ligands across structures
    (``{"ATP": "LIG", "ANP": "LIG"}``), or an MDAnalysis selection string
    (``"resname ATP and resid 401"``). A single residue name must be given as
    a list, since a bare string is read as a selection.
    """

    selection: Optional[str] = None
    labels: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def parse(cls, ligands) -> "LigandSpec":
        if ligands is None:
            return cls()
        if isinstance(ligands, LigandSpec):
            return ligands
        if isinstance(ligands, str):
            return cls(selection=ligands) if ligands.strip() else cls()
        if isinstance(ligands, Mapping):
            labels = {str(name): str(label) for name, label in ligands.items()}
            names = list(labels)
        else:
            labels = {}
            names = [str(name) for name in ligands]
        if not names:
            return cls()
        return cls(selection=f"resname {' '.join(names)}", labels=labels)

    @property
    def clause(self) -> Optional[str]:
        """Selection of every atom of each named ligand residue."""
        if self.selection is None:
            return None
        return f"(byres ({self.selection}))"


def residue_label(residue) -> str:
    """``NAME-NUM-CHAIN`` for an MDAnalysis residue."""
    atom = residue.atoms[0]
    chain = str(getattr(atom, "chainID", "") or getattr(atom, "segid", "") or "")
    return f"{residue.resname}-{int(residue.resid)}-{chain}"


def _listed(residues) -> str:
    labels = [residue_label(residue) for residue in residues]
    shown = ", ".join(labels[:_MAX_LISTED])
    if len(labels) > _MAX_LISTED:
        shown += f", and {len(labels) - _MAX_LISTED} more"
    return shown


def _water_clause(water_names: Collection[str]) -> str:
    return f"resname {' '.join(sorted(set(water_names)))}"


def ligand_residues(universe, spec: LigandSpec, water_names: Collection[str]):
    """Residues named by ``spec``, checked against the macromolecule and waters."""
    if spec.selection is None:
        return universe.residues[[]]
    try:
        atoms = universe.select_atoms(spec.clause)
    except Exception as exc:
        raise ValueError(
            f"ligands={spec.selection!r} is not a valid MDAnalysis selection ({exc}). "
            "Pass residue names as a list, for example ligands=['ATP']."
        ) from exc
    if len(atoms) == 0:
        raise ValueError(f"ligands matched no atoms: {spec.selection}")
    residues = atoms.residues
    overlap = residues.atoms.select_atoms(
        f"{macromolecule_selection()} or {_water_clause(water_names)}"
    ).residues
    if len(overlap):
        raise ValueError(
            "ligands must not select protein, nucleic-acid, or water residues; "
            f"it matched {_listed(overlap)}"
        )
    return residues


def ligand_keys(ligands) -> dict:
    """``(resname, resid)`` of each named ligand residue mapped to its chain IDs and segids."""
    keys: dict = {}
    for residue in ligands:
        atom = residue.atoms[0]
        chains = {str(getattr(atom, "chainID", "") or ""), str(getattr(atom, "segid", "") or "")}
        keys.setdefault((str(residue.resname), int(residue.resid)), set()).update(chains - {""})
    return keys


def mark_ligand_endpoints(result, keys: Mapping, labels: Mapping[str, str]):
    """Give named-ligand endpoints kind LIGAND and part ``whole``.

    Detectors label ligand atoms with protein main-chain and side-chain
    parts, so one ligand–residue contact can arrive under several parts.
    Those become one interaction at its shortest distance, scored on each
    frame by its best part. A ligand with a comparison label carries it in
    ``attributes["ligand_label"]``.
    """
    from dataclasses import replace

    import pandas as pd

    if not keys:
        return result

    def mark(endpoint):
        try:
            key = (str(endpoint.name), int(endpoint.number))
        except (TypeError, ValueError):
            return endpoint
        chains = keys.get(key)
        if chains is None or (endpoint.chain and chains and endpoint.chain not in chains):
            return endpoint
        attributes = dict(endpoint.attributes)
        if endpoint.name in labels:
            attributes["ligand_label"] = labels[endpoint.name]
        return replace(endpoint, kind=MoleculeKind.LIGAND, part="whole", attributes=attributes)

    marked = [
        replace(
            interaction,
            endpoint1=mark(interaction.endpoint1),
            endpoint2=mark(interaction.endpoint2),
        )
        for interaction in result.interactions
    ]
    groups: dict = {}
    for index, interaction in enumerate(marked):
        groups.setdefault(interaction.key, []).append(index)
    interactions = [
        replace(
            marked[indices[0]],
            distance=min(marked[index].distance for index in indices),
        )
        for indices in groups.values()
    ]
    scores = result.scores
    merging = len(groups) < len(marked)
    if scores is not None and merging:
        scores = pd.concat(
            [
                scores.iloc[:, indices].max(axis=1).rename(scores.columns[indices[0]])
                for indices in groups.values()
            ],
            axis=1,
        )
    channels = {}
    for name, channel in result.score_channels.items():
        if name == result.scoring_type or channel.shape[1] != len(marked):
            continue
        if merging:
            channel = _merge_channel_columns(channel, list(groups.values()), name)
        channels[name] = channel
    return ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type=result.scoring_type,
        source_file=result.source_file,
        metadata=result.metadata,
        score_channels=channels,
    )


def _merge_channel_columns(channel: pd.DataFrame, groups, name: str) -> pd.DataFrame:
    """One column per group: type bits are OR-ed (VDW kept only without a specific type), others take the max."""
    import pandas as pd

    from kinship.core.type_bits import TYPE_DTYPE, TYPES_CHANNEL, with_vdw_fallback

    columns = []
    for indices in groups:
        block = channel.iloc[:, indices]
        if name == TYPES_CHANNEL:
            bits = np.bitwise_or.reduce(block.to_numpy(dtype=TYPE_DTYPE), axis=1)
            merged = pd.Series(with_vdw_fallback(bits, bits != 0), index=channel.index)
        else:
            merged = block.max(axis=1)
        columns.append(merged.rename(channel.columns[indices[0]]))
    return pd.concat(columns, axis=1)


def warn_left_out_residues(universe, ligands, water_names: Collection[str]) -> None:
    """Warn about multi-atom residues that are analyzed only when named as ligands."""
    kept = universe.select_atoms(
        f"{macromolecule_selection()} or {_water_clause(water_names)}"
    ).residues.resindices
    known = np.union1d(kept, ligands.resindices)
    left_out = [
        residue
        for residue in universe.residues[~np.isin(universe.residues.resindices, known)]
        if len(residue.atoms) > 1
    ]
    if left_out:
        warnings.warn(
            "Left out of contact analysis (not protein, nucleic acid, water, or a "
            f"named ligand): {_listed(left_out)}. Pass ligands=[...] to include them.",
            UserWarning,
            stacklevel=3,
        )


def warn_custom_residue_atoms(universe) -> None:
    """Warn when a custom residue lacks a backbone atom or a heavy atom its entry names."""
    for custom in registry.CUSTOM_RESIDUES:  # read at call time: the list can be replaced
        residues = universe.select_atoms(f"resname {custom.name}").residues
        expected = {"N", "CA", "C", "O"} | custom.heavy_atom_names()
        missing = set()
        lacking = []
        for residue in residues:
            absent = expected - set(residue.atoms.names)
            if absent:
                missing |= absent
                lacking.append(residue)
        if lacking:
            warnings.warn(
                f"Custom residue {custom.name} lacks atoms {', '.join(sorted(missing))} "
                f"in {_listed(lacking)}. Check its atom names in "
                "kinship/chemistry/custom_residues.py and the protein backbone (N, CA, C, O).",
                UserWarning,
                stacklevel=3,
            )


def check_fast_ligand_numbering(universe, ligands) -> None:
    """Fast analysis keys residues by number, so a ligand must not share one.

    That covers a macromolecule residue and another named ligand, such as
    one ATP 401 in each chain of a dimer.
    """
    if len(ligands) == 0:
        return
    numbers = set(universe.select_atoms(macromolecule_selection()).resids.tolist())
    shared = [residue for residue in ligands if int(residue.resid) in numbers]
    if shared:
        raise ValueError(
            "Fast trajectory analysis identifies residues by number, and these "
            f"ligands share a number with a protein or nucleic-acid residue: {_listed(shared)}. "
            "Renumber the ligands or use fast=False."
        )
    counts = Counter(int(residue.resid) for residue in ligands)
    repeated = [residue for residue in ligands if counts[int(residue.resid)] > 1]
    if repeated:
        raise ValueError(
            "Fast trajectory analysis identifies residues by number, and these "
            f"named ligands share a number with each other: {_listed(repeated)}. "
            "Their contacts would be merged. Renumber the ligands or use fast=False."
        )
