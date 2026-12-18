"""Custom protein residues from custom_residues.py, and registry-aware protein selection."""

import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import MDAnalysis as mda
import pytest

from kinship.alignment.sequence_utils import THREE_TO_ONE
from kinship.chemistry.registry import CUSTOM_RESIDUES, HYDROPHOBIC_RESIDUES, PROTEIN_RESIDUE_NAMES
from kinship.chemistry.residue_spec import (
    CustomResidue,
    check_custom_residues,
    merge_custom_atoms,
    resolve_role_sets,
)
from kinship.contacts.selections import protein_selection
from kinship.protein_path.topology import protein_residues

PDB = Path(__file__).parent / "1XTS_with_H.pdb"
BUILTIN = frozenset({"LYS", "ASP", "ARG", "PHE", "LEU", "HIS", "HIP", "SER"})
ROLES = {
    "salt_positive": frozenset({"LYS", "ARG", "HIP"}),
    "salt_negative": frozenset({"ASP"}),
    "cationic": frozenset({"LYS", "ARG", "HIP"}),
    "aromatic": frozenset({"PHE", "HIS", "HIP"}),
    "hydrophobic": frozenset({"LEU", "PHE"}),
    "polar": frozenset({"SER", "HIS", "HIP"}),
}


def _universe_with(renames):
    """1XTS with the residues numbered in ``renames`` given new names."""
    universe = mda.Universe(str(PDB))
    for residue in universe.residues:
        if int(residue.resid) in renames:
            residue.resname = renames[int(residue.resid)]
    return universe


# ---- the shipped list ------------------------------------------------------

def test_shipped_list_has_the_metal_coordinating_aspartate():
    """ASX (GcL lactonase): a modified, metal-coordinating aspartate typed like ASP."""
    from kinship.chemistry import DEFAULT_CHEMISTRY
    from kinship.chemistry.registry import SALT_NEGATIVE_RESIDUES
    from kinship.contacts.detectors.salt_bridge import SB_RES_ATOMS_NEGATIVE
    from kinship.core.endpoints import MoleculeKind

    assert [residue.name for residue in CUSTOM_RESIDUES] == ["ASX"]
    assert "ASX" in PROTEIN_RESIDUE_NAMES
    assert DEFAULT_CHEMISTRY.kind_for("ASX") == MoleculeKind.PROTEIN
    assert "ASX" in SALT_NEGATIVE_RESIDUES
    assert SB_RES_ATOMS_NEGATIVE["ASX"] == SB_RES_ATOMS_NEGATIVE["ASP"]


# ---- protein selection (registered names the MDAnalysis keyword misses) ----

def test_protein_selection_keeps_phosphoresidues():
    serine = int(mda.Universe(str(PDB)).select_atoms("resname SER").residues[0].resid)
    universe = _universe_with({serine: "SEP"})
    assert serine not in universe.select_atoms("protein").residues.resids
    assert serine in universe.select_atoms(protein_selection()).residues.resids
    assert serine in protein_residues(universe).resids
    assert len(protein_residues(universe)) == len(protein_residues(mda.Universe(str(PDB))))


def test_selenomethionine_is_protein():
    assert {"MSE", "CSS"} <= PROTEIN_RESIDUE_NAMES
    assert "MSE" in HYDROPHOBIC_RESIDUES
    assert THREE_TO_ONE["MSE"] == "M"
    assert THREE_TO_ONE["CSS"] == "C"


# ---- CustomResidue fields --------------------------------------------------

def test_fields_are_normalized():
    residue = CustomResidue(
        "aly",
        one_letter="k",
        hbond_donors={"NZ": "HZ"},
        hbond_acceptors="OH",
        aromatic_rings=[["CG", "CE1", "CE2"]],
    )
    assert residue.name == "ALY"
    assert residue.one_letter == "K"
    assert residue.hbond_donors == (("NZ", ("HZ",)),)
    assert residue.hbond_acceptors == ("OH",)
    assert residue.aromatic_rings == (("CG", "CE1", "CE2"),)
    assert residue.heavy_atom_names() == {"NZ", "OH", "CG", "CE1", "CE2"}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"one_letter": "KK"}, "single letter"),
        ({"one_letter": "K", "aromatic_rings": "CG CE1 CE2"}, "list of rings"),
        ({"one_letter": "K", "aromatic_rings": ["CG CE1"]}, "three atom names"),
        ({"one_letter": "K", "cation_atom": "NZ CE"}, "one atom name"),
        ({"one_letter": "K", "hbond_donors": ["NZ"]}, "maps each donor"),
        ({"one_letter": "K", "hydrophobic": "yes"}, "True, False, or None"),
    ],
)
def test_bad_fields_fail_on_creation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CustomResidue("XYZ", **kwargs)


@pytest.mark.parametrize(
    "residues, message",
    [
        ([CustomResidue("XLY", "K"), CustomResidue("XLY", "K")], "listed twice"),
        ([CustomResidue("LYS", "K")], "already defines LYS"),
        ([CustomResidue("XLY", "K", replace=True)], "no built-in XLY"),
        ([CustomResidue("XLY", "K", like="LYZ")], "not a KINSHIP protein residue"),
        ([CustomResidue("XB", "K", like="XA"), CustomResidue("XA", "K")], "not a KINSHIP protein residue"),
        ([CustomResidue("HOH", "K")], "nucleotide or water"),
    ],
)
def test_bad_lists_fail_on_import(residues, message):
    with pytest.raises(ValueError, match=message):
        check_custom_residues(residues, BUILTIN, reserved={"HOH"})


def test_like_may_name_an_earlier_custom_residue():
    residues = [CustomResidue("XA", "K", like="LYS"), CustomResidue("XB", "K", like="XA")]
    assert check_custom_residues(residues, BUILTIN) == tuple(residues)


# ---- role sets -------------------------------------------------------------

def test_roles_copy_like_and_take_explicit_fields():
    sets = resolve_role_sets(
        [
            CustomResidue("XLY", "K", like="LYS"),
            CustomResidue("XLN", "K", like="LYS", salt_bridge_positive="", cation_atom=""),
            CustomResidue("XPH", "F", aromatic_rings=["CG CE1 CE2"], hydrophobic=True),
            CustomResidue("ALY", "K", hbond_donors={"NZ": ["HZ"]}),
            CustomResidue("HIS", "H", like="HIP", replace=True),
            CustomResidue("XLB", "K", like="XLY"),
        ],
        ROLES,
    )
    assert "XLY" in sets["salt_positive"] and "XLY" in sets["cationic"]
    assert "XLN" not in sets["salt_positive"] and "XLN" not in sets["cationic"]
    assert "XPH" in sets["aromatic"] and "XPH" in sets["hydrophobic"]
    assert "XPH" not in sets["polar"]
    assert "ALY" in sets["polar"] and "ALY" not in sets["salt_positive"]
    assert "HIS" in sets["salt_positive"] and "HIS" in sets["aromatic"]
    assert "XLB" in sets["salt_positive"]


def test_explicit_empty_hbond_fields_clear_polar():
    sets = resolve_role_sets(
        [CustomResidue("XSR", "S", like="SER", hbond_donors={}, hbond_acceptors=[])],
        ROLES,
    )
    assert "XSR" not in sets["polar"]


# ---- detector tables -------------------------------------------------------

def test_merge_copies_like_and_converts_explicit_atoms():
    table = {"LYS": ["NZ"], "HIS": ["ND1"]}
    merge_custom_atoms(
        table,
        "hbond_acceptors",
        list,
        [
            CustomResidue("XLY", "K", like="LYS"),
            CustomResidue("ALY", "K", hbond_acceptors="OH"),
            CustomResidue("HIS", "H", hbond_acceptors=[], replace=True),
            CustomResidue("XLE", "L", like="LEU"),
        ],
    )
    assert table == {"LYS": ["NZ"], "XLY": ["NZ"], "ALY": ["OH"]}
    table["XLY"].append("CE")
    assert table["LYS"] == ["NZ"]


def test_merge_drops_entries_converted_to_none():
    plane = {"ARG": "NH1 NH2 NE"}
    residues = [CustomResidue("XAR", "R", like="ARG"), CustomResidue("XAN", "R", like="ARG", cation_atom="NE")]
    merge_custom_atoms(plane, "cation_atom", lambda _atom: None, residues)
    assert plane == {"ARG": "NH1 NH2 NE", "XAR": "NH1 NH2 NE"}


# ---- end to end: custom names give the built-in contacts ----------------

_RUNNER = textwrap.dedent('''
    import sys, types, warnings
    from collections import Counter

    RENAMES = {"LYS": "XLY", "ASP": "XAS", "ARG": "XAR", "PHE": "XPH"}

    def _custom(name):
        if name != "CUSTOM_RESIDUES":
            raise AttributeError(name)
        from kinship.chemistry.residue_spec import CustomResidue
        return [
            CustomResidue("XLY", one_letter="K", like="LYS"),
            CustomResidue("XAS", one_letter="D", salt_bridge_negative="OD1 OD2", hbond_acceptors=["OD1", "OD2"]),
            CustomResidue("XAR", one_letter="R", like="ARG"),
            CustomResidue("XPH", one_letter="F", aromatic_rings=["CG CE1 CE2"], hydrophobic=True),
        ]

    # Stands in for custom_residues.py, which the registry reads at import.
    fake = types.ModuleType("kinship.chemistry.custom_residues")
    fake.__getattr__ = _custom
    sys.modules["kinship.chemistry.custom_residues"] = fake

    from kinship.alignment.sequence_utils import three_to_one_letter
    from kinship.contacts import ContactAnalyzer
    from kinship.core.endpoints import MoleculeKind

    source, renamed = sys.argv[1], sys.argv[2]
    with open(source) as handle, open(renamed, "w") as out:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")) and line[17:20] in RENAMES:
                line = line[:17] + RENAMES[line[17:20]] + line[20:]
            out.write(line)
    back = {new: old for old, new in RENAMES.items()}

    def keyed(result):
        keys = Counter()
        for interaction in result.interactions:
            ends = sorted(
                (back.get(e.name, e.name), e.number, e.part, e.kind.value)
                for e in (interaction.endpoint1, interaction.endpoint2)
            )
            keys[(interaction.interaction_type.value, *ends, round(float(interaction.distance), 3))] += 1
        return keys

    assert three_to_one_letter(["XLY", "XAS", "XAR", "XPH"]) == "KDRF"
    assert MoleculeKind.from_name("XLY") == MoleculeKind.PROTEIN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original = keyed(ContactAnalyzer().analyze(source))
        custom = keyed(ContactAnalyzer().analyze(renamed))
    types_seen = {key[0] for key in original}
    assert {"saltbridge", "hbond", "pipi", "cationpi", "hydrophobic"} <= types_seen, types_seen
    assert original == custom, (original - custom, custom - original)
''')


def test_custom_names_reproduce_builtin_contacts(tmp_path):
    """LYS/ASP/ARG/PHE renamed to custom residues give identical contacts.

    Runs in a fresh interpreter because custom residues are read at import.
    """
    source = tmp_path / PDB.name
    source.write_bytes(PDB.read_bytes())
    runner = tmp_path / "runner.py"
    runner.write_text(_RUNNER)
    completed = subprocess.run(
        [sys.executable, str(runner), str(source), str(tmp_path / "renamed.pdb")],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]


def test_missing_custom_atoms_warn(monkeypatch):
    from kinship.chemistry import registry
    from kinship.contacts.selections import warn_custom_residue_atoms

    lysine = int(mda.Universe(str(PDB)).select_atoms("resname LYS").residues[0].resid)
    universe = _universe_with({lysine: "XLY"})
    monkeypatch.setattr(
        registry,
        "CUSTOM_RESIDUES",
        (CustomResidue("XLY", "K", salt_bridge_positive="NZ", cation_atom="NQ"),),
    )
    with pytest.warns(UserWarning, match=r"XLY lacks atoms NQ"):
        warn_custom_residue_atoms(universe)
    monkeypatch.setattr(registry, "CUSTOM_RESIDUES", (CustomResidue("XLY", "K", like="LYS"),))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_custom_residue_atoms(universe)
