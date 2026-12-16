"""The ``CustomResidue`` record and how its entries reach the role sets and detector tables.

Users list residues in ``kinship/chemistry/custom_residues.py``; this module
checks them and merges them in. ``registry.py`` applies them to the residue
name sets at import, and each detector merges them into its atom table with
``add_custom_atoms`` (from the registry), so worker processes see them too.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, MutableMapping, Optional, Sequence, Union

AtomNames = Union[str, Sequence[str]]

# Role sets a custom residue can join, and the field that sets each one.
ROLE_FIELDS = {
    "salt_positive": "salt_bridge_positive",
    "salt_negative": "salt_bridge_negative",
    "cationic": "cation_atom",
    "aromatic": "aromatic_rings",
    "hydrophobic": "hydrophobic",
}


def _names(value: AtomNames, field: str, residue: str) -> tuple[str, ...]:
    """Atom names from ``"OD1 OD2"`` or ``["OD1", "OD2"]``."""
    if isinstance(value, str):
        names = value.split()
    else:
        names = [str(name).strip() for name in value]
    if any(not name or " " in name for name in names):
        raise ValueError(f"CustomResidue {residue}: {field} has an empty or spaced atom name: {value!r}")
    return tuple(names)


@dataclass(frozen=True)
class CustomResidue:
    """One custom protein residue. See ``custom_residues.py`` for how to fill it in.

    A field left as ``None`` is copied from ``like`` (or left empty without
    ``like``). An empty value (``""``, ``[]``, ``{}``, ``False``) clears that
    role even when ``like`` has it.
    """

    name: str
    one_letter: str
    like: Optional[str] = None
    salt_bridge_positive: Optional[AtomNames] = None
    salt_bridge_negative: Optional[AtomNames] = None
    hbond_donors: Optional[Mapping[str, AtomNames]] = None
    hbond_acceptors: Optional[AtomNames] = None
    aromatic_rings: Optional[Sequence[AtomNames]] = None
    cation_atom: Optional[str] = None
    hydrophobic: Optional[bool] = None
    replace: bool = False

    def __post_init__(self) -> None:
        name = str(self.name).strip().upper()
        if not name or " " in name:
            raise ValueError(f"CustomResidue name must be one word, got {self.name!r}")
        set_ = lambda field, value: object.__setattr__(self, field, value)  # noqa: E731
        set_("name", name)
        letter = str(self.one_letter).strip().upper()
        if len(letter) != 1 or not letter.isalpha():
            raise ValueError(f"CustomResidue {name}: one_letter must be a single letter, got {self.one_letter!r}")
        set_("one_letter", letter)
        if self.like is not None:
            set_("like", str(self.like).strip().upper())
            if self.like == name:
                raise ValueError(f"CustomResidue {name}: like= cannot name the residue itself")
        for field in ("salt_bridge_positive", "salt_bridge_negative", "hbond_acceptors"):
            value = getattr(self, field)
            if value is not None:
                set_(field, _names(value, field, name))
        if self.hbond_donors is not None:
            if not isinstance(self.hbond_donors, Mapping):
                raise ValueError(
                    f"CustomResidue {name}: hbond_donors maps each donor atom to its hydrogens, "
                    "for example {'NZ': ['HZ1', 'HZ2']}"
                )
            set_("hbond_donors", tuple(
                (str(donor).strip(), _names(hydrogens, "hbond_donors", name))
                for donor, hydrogens in self.hbond_donors.items()
            ))
        if self.aromatic_rings is not None:
            if isinstance(self.aromatic_rings, str):
                raise ValueError(
                    f"CustomResidue {name}: aromatic_rings is a list of rings, "
                    f"for example ['CG CE1 CE2'], got {self.aromatic_rings!r}"
                )
            rings = tuple(_names(ring, "aromatic_rings", name) for ring in self.aromatic_rings)
            if any(len(ring) < 3 for ring in rings):
                raise ValueError(f"CustomResidue {name}: each aromatic ring needs at least three atom names")
            set_("aromatic_rings", rings)
        if self.cation_atom is not None:
            atom = str(self.cation_atom).strip()
            if " " in atom:
                raise ValueError(f"CustomResidue {name}: cation_atom is one atom name, got {self.cation_atom!r}")
            set_("cation_atom", atom)
        if self.hydrophobic is not None and not isinstance(self.hydrophobic, bool):
            raise ValueError(f"CustomResidue {name}: hydrophobic must be True, False, or None")

    def heavy_atom_names(self) -> frozenset[str]:
        """Heavy atoms this entry names itself (not those copied from ``like``).

        Donor hydrogens are left out: when a listed name is absent, the
        hydrogen-bond detector finds the donor's hydrogens by distance.
        """
        names = set()
        for field in ("salt_bridge_positive", "salt_bridge_negative", "hbond_acceptors"):
            names.update(getattr(self, field) or ())
        for donor, _hydrogens in self.hbond_donors or ():
            names.add(donor)
        for ring in self.aromatic_rings or ():
            names.update(ring)
        if self.cation_atom:
            names.add(self.cation_atom)
        return frozenset(names)


def check_custom_residues(
    residues: Iterable[CustomResidue],
    builtin_protein: Iterable[str],
    reserved: Iterable[str] = (),
) -> tuple[CustomResidue, ...]:
    """The residues in order, after checking names and ``like=`` against the built-ins.

    ``reserved`` holds non-protein registry names (nucleotides, waters),
    which a custom residue may never take.
    """
    residues = tuple(residues)
    builtin = frozenset(builtin_protein)
    reserved = frozenset(reserved)
    seen: set[str] = set()
    for residue in residues:
        if not isinstance(residue, CustomResidue):
            raise TypeError(f"CUSTOM_RESIDUES holds CustomResidue(...) entries, got {residue!r}")
        name = residue.name
        if name in seen:
            raise ValueError(f"CustomResidue {name} is listed twice in CUSTOM_RESIDUES")
        if name in reserved:
            raise ValueError(f"CustomResidue {name}: that name is a nucleotide or water in KINSHIP")
        if name in builtin and not residue.replace:
            raise ValueError(
                f"CustomResidue {name}: KINSHIP already defines {name}. "
                "Pass replace=True to override it, or choose another name."
            )
        if residue.replace and name not in builtin:
            raise ValueError(
                f"CustomResidue {name}: replace=True, but KINSHIP has no built-in {name} to replace"
            )
        if residue.like is not None and residue.like not in builtin and residue.like not in seen:
            raise ValueError(
                f"CustomResidue {name}: like={residue.like!r} is not a KINSHIP protein residue "
                "or a custom residue listed above it"
            )
        seen.add(name)
    return residues


def resolve_role_sets(
    residues: Iterable[CustomResidue],
    role_sets: Mapping[str, frozenset],
) -> dict[str, frozenset]:
    """``role_sets`` (keyed as in ``ROLE_FIELDS``) with each custom residue added or removed.

    Residues are applied in order, so ``like=`` can name an earlier custom residue.
    """
    sets = {role: set(names) for role, names in role_sets.items()}
    for residue in residues:
        for role, field in ROLE_FIELDS.items():
            value = getattr(residue, field)
            if value is None:
                member = residue.like is not None and residue.like in sets[role]
            else:
                member = bool(value)
            if member:
                sets[role].add(residue.name)
            else:
                sets[role].discard(residue.name)
        if "polar" in sets:
            # Polar when it lists a side-chain donor or acceptor, or inherits one.
            inherited = residue.like is not None and residue.like in sets["polar"]
            fields = (residue.hbond_donors, residue.hbond_acceptors)
            member = any(fields) or (inherited and None in fields)
            if member:
                sets["polar"].add(residue.name)
            else:
                sets["polar"].discard(residue.name)
    return {role: frozenset(names) for role, names in sets.items()}


def merge_custom_atoms(
    table: MutableMapping,
    field: str,
    convert: Callable[[object], object],
    residues: Iterable[CustomResidue],
) -> None:
    """Add each residue's ``field`` atoms to a detector table, in place.

    An unset field copies the ``like`` residue's entry. An empty field, or a
    ``convert`` result of None, removes the name from the table.
    """
    for residue in residues:
        value = getattr(residue, field)
        if value is None:
            if residue.like is not None and residue.like in table:
                table[residue.name] = copy.deepcopy(table[residue.like])
            else:
                table.pop(residue.name, None)
            continue
        entry = convert(value) if value else None
        if entry is None:
            table.pop(residue.name, None)
        else:
            table[residue.name] = entry
