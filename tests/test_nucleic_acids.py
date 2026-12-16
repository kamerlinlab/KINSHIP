"""Nucleic-acid contacts and alignment on a real RNA hairpin with hydrogens.

1K5I from MDAnalysisTests (CHARMM36): GGACCCGGGCUCAACCUGGGUCC, one strand of
23 nucleotides. Its 5' end carries H5T on O5', its 3' end H3T on O3', and
CHARMM names the 2'-hydroxyl hydrogen H2'.
"""

import warnings

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.core.selection import NucleicSelection
from MDAnalysisTests.datafiles import RNA_PDB, RNA_PSF

from kinship.chemistry.registry import DEFAULT_CHEMISTRY, NUCLEIC_ONE_LETTER
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.contacts.detectors.hbond import HydrogenBondDetector
from kinship.core.endpoints import MoleculeKind
from kinship.core.interaction_types import InteractionType

# Seven stem pairs (G7·U17 is a wobble) and G9–C15 closing the loop.
BASE_PAIRS = {(1, 23), (2, 22), (3, 21), (4, 20), (5, 19), (6, 18), (7, 17), (9, 15)}
CHARMM_TO_LETTER = {"GUA": "G", "ADE": "A", "CYT": "C", "URA": "U"}


@pytest.fixture(scope="module")
def rna():
    universe = mda.Merge(mda.Universe(RNA_PSF, RNA_PDB).select_atoms("nucleic"))
    universe.add_TopologyAttr("chainIDs", ["A"] * len(universe.atoms))
    return universe


def _rna_pdb(rna, path, naming="charmm", offset=0, shift=None):
    """Write the hairpin with CHARMM, AMBER (G5 … C3) or GROMACS (RG5 … RC3) names.

    ``shift`` maps a residue number to a translation applied to it.
    """
    universe = mda.Merge(rna.atoms)
    if naming != "charmm":
        prefix = "R" if naming == "gromacs" else ""
        residues = universe.residues
        for residue in residues:
            residue.resname = prefix + CHARMM_TO_LETTER[residue.resname]
        residues[0].resname += "5"
        residues[-1].resname += "3"
        for atom in universe.atoms:
            atom.name = {"H5T": "HO5'", "H3T": "HO3'"}.get(atom.name, atom.name)
    for number, vector in (shift or {}).items():
        moved = universe.select_atoms(f"resid {number}")
        moved.positions = moved.positions + np.asarray(vector)
    universe.residues.resids = universe.residues.resids + offset
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        universe.atoms.write(str(path))
    return str(path)


def _analyze(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ContactAnalyzer(scoring="binary").analyze(path, **kwargs)
    return result, [str(warning.message) for warning in caught]


def _pairs(result, kind):
    return {
        tuple(sorted((interaction.endpoint1.number, interaction.endpoint2.number)))
        for interaction in result.interactions
        if interaction.interaction_type == kind
    }


def test_every_nucleotide_name_is_registered():
    amber_rna = {f"{base}{end}" for base in "ACGU" for end in ("5", "3", "N")}
    for name in set(NucleicSelection.nucl_res) | amber_rna:
        assert DEFAULT_CHEMISTRY.kind_for(name) == MoleculeKind.NUCLEIC_ACID, name
        assert MoleculeKind.from_name(name) == MoleculeKind.NUCLEIC_ACID, name
    assert NUCLEIC_ONE_LETTER["RU5"] == "U"
    assert NUCLEIC_ONE_LETTER["DT3"] == "T"
    assert NUCLEIC_ONE_LETTER["ADE"] == "A"


@pytest.mark.parametrize("naming", ["charmm", "amber", "gromacs"])
def test_terminal_and_force_field_names_give_the_same_contacts(rna, tmp_path, naming):
    result, messages = _analyze(_rna_pdb(rna, tmp_path / f"{naming}.pdb", naming))
    assert not [message for message in messages if "Left out" in message]
    assert _pairs(result, InteractionType.BASE_PAIR) == BASE_PAIRS
    assert {
        endpoint.kind
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
    } == {MoleculeKind.NUCLEIC_ACID}


def test_base_pairs_list_their_hydrogen_bonds_and_stacked_neighbors_are_not_pairs(rna, tmp_path):
    result, _ = _analyze(_rna_pdb(rna, tmp_path / "rna.pdb"))
    pairs = {
        tuple(sorted((interaction.endpoint1.number, interaction.endpoint2.number))): interaction
        for interaction in result.interactions
        if interaction.interaction_type == InteractionType.BASE_PAIR
    }
    # Watson–Crick G·C and A·U; the old 2-polar-atom rule also paired stacked
    # neighbors (2,3), (9,10), (14,15) and missed A3–U21.
    assert pairs[(1, 23)].metadata["atoms"] == ["N1-N3", "N2-O2", "N4-O6"]
    assert pairs[(3, 21)].metadata["atoms"] == ["N3-N1", "N6-O4"]
    for interaction in pairs.values():
        assert (interaction.endpoint1.part, interaction.endpoint2.part) == ("bs", "bs")


def test_stacking_checks_the_angle_between_base_planes(rna, tmp_path):
    result, _ = _analyze(_rna_pdb(rna, tmp_path / "rna.pdb"))
    stacks = {
        tuple(sorted((interaction.endpoint1.number, interaction.endpoint2.number))): interaction
        for interaction in result.interactions
        if interaction.interaction_type == InteractionType.BASE_STACKING
    }
    assert {(1, 2), (3, 4), (13, 14), (19, 20)} <= set(stacks)
    # Loop steps whose bases are tilted 45–48° apart are not stacked.
    assert not {(8, 9), (10, 11)} & set(stacks)
    assert all(0 < interaction.metadata["plane_angle"] <= 35 for interaction in stacks.values())
    assert {stack.endpoint1.part for stack in stacks.values()} == {"bs"}


def test_hydrogen_bonds_between_nucleotides_involve_the_sugar_or_backbone(rna, tmp_path):
    result, _ = _analyze(_rna_pdb(rna, tmp_path / "rna.pdb"))
    hbonds = [
        interaction for interaction in result.interactions
        if interaction.interaction_type == InteractionType.HBOND
    ]
    parts = {
        (hbond.endpoint1.number, hbond.endpoint2.number): (hbond.endpoint1.part, hbond.endpoint2.part)
        for hbond in hbonds
    }
    # The 2'-hydroxyl of one nucleotide to the O4' of the next (CHARMM H2').
    assert parts[(3, 4)] == ("su", "su")
    # Base–base hydrogen bonds are base pairs, never H-bonds.
    assert all(pair != ("bs", "bs") for pair in parts.values())


def test_nucleotide_parts_are_backbone_sugar_and_base(rna, tmp_path):
    from kinship.contacts.detectors.base import chemistry_part

    guanine = DEFAULT_CHEMISTRY.get("G")
    assert {name: chemistry_part(guanine, name) for name in ("P", "OP1", "O5'", "O3'")} == dict.fromkeys(
        ("P", "OP1", "O5'", "O3'"), "bb"
    )
    assert {chemistry_part(guanine, name) for name in ("C5'", "C4'", "O4'", "C1'", "O2'")} == {"su"}
    assert {chemistry_part(guanine, name) for name in ("N9", "N7", "O6", "N2")} == {"bs"}
    result, _ = _analyze(_rna_pdb(rna, tmp_path / "rna.pdb"))
    found = {
        endpoint.part
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
    }
    assert {"bb", "su", "bs"} <= found <= {"bb", "su", "bs", "wc"}


def _cytidine(rna):
    """C12 of the hairpin, its heavy atoms, and the part of each heavy atom."""
    from kinship.contacts.detectors.base import chemistry_part

    cytidine = rna.select_atoms("resid 12")
    heavy = cytidine.select_atoms("not name H*")
    parts = {name: chemistry_part(DEFAULT_CHEMISTRY.get("CYT"), name) for name in heavy.names}
    return cytidine, heavy, parts


def _clear_point(cytidine, target, distance, avoid):
    """The point ``distance`` Å from atom ``target`` that is farthest from every ``avoid`` atom."""
    directions = np.random.default_rng(0).normal(size=(2000, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    points = cytidine.select_atoms(f"name {target}")[0].position + distance * directions
    clearance = np.linalg.norm(points[:, None] - avoid.positions[None], axis=2).min(axis=1)
    return points[clearance.argmax()]


def _with_cytidine(cytidine, extra):
    """C12 as residue 1 of chain A, plus ``extra`` (name, resname, resid, chain, position) atoms."""
    residues = list(dict.fromkeys((resname, resid, chain) for _, resname, resid, chain, _ in extra))
    built = mda.Universe.empty(
        len(cytidine) + len(extra),
        n_residues=1 + len(residues),
        atom_resindex=[0] * len(cytidine)
        + [1 + residues.index((resname, resid, chain)) for _, resname, resid, chain, _ in extra],
        trajectory=True,
    )
    built.add_TopologyAttr("names", list(cytidine.names) + [atom[0] for atom in extra])
    built.add_TopologyAttr("resnames", ["CYT"] + [residue[0] for residue in residues])
    built.add_TopologyAttr("resids", [1] + [residue[1] for residue in residues])
    built.add_TopologyAttr("chainIDs", ["A"] * len(cytidine) + [atom[3] for atom in extra])
    built.atoms.positions = np.vstack([cytidine.positions] + [np.asarray(atom[4])[None] for atom in extra])
    return built


@pytest.mark.parametrize(
    "targets, expected",
    [(("O1P",), "bb"), (("O2'",), "su"), (("N4",), "bs"), (("O1P", "N4"), "wc")],
)
def test_vdw_reports_the_nucleotide_part_it_touches(rna, targets, expected):
    from kinship.contacts.detectors.vdw import VanDerWaalsDetector

    # A leucine carbon 3.5 Å from each target atom and more than 4.5 Å from
    # every atom of the other parts; touching two parts is the whole residue.
    cytidine, heavy, parts = _cytidine(rna)
    probes = []
    for name, target in zip(("CB", "CG"), targets):
        others = heavy.select_atoms(
            "name " + " ".join(other for other, part in parts.items() if part != parts[target])
        )
        point = _clear_point(cytidine, target, 3.5, others)
        assert np.linalg.norm(others.positions - point, axis=1).min() > 4.5
        probes.append((name, "LEU", 2, "A", point))
    found = VanDerWaalsDetector().detect(1, 2, _with_cytidine(cytidine, probes), "A", "A")
    assert [(contact.endpoint1.part, contact.endpoint2.part) for contact in found] == [(expected, "sc")]


@pytest.mark.parametrize("hydrogens", [True, False], ids=["hbond-detector", "distance-search"])
def test_water_hbonds_report_the_nucleotide_part(rna, tmp_path, hydrogens):
    # One water 2.8 Å from a phosphate oxygen, the 2'-hydroxyl, and the base
    # N3, each more than 3.5 Å from every other polar atom. Waters with
    # hydrogens go through the H-bond detector, waters without through the
    # heavy-atom distance search.
    cytidine, heavy, _ = _cytidine(rna)
    waters = []
    for number, target in enumerate(("O1P", "O2'", "N3"), start=101):
        polar = heavy.select_atoms(f"(name O* N*) and not name {target}")
        oxygen = _clear_point(cytidine, target, 2.8, polar)
        assert np.linalg.norm(polar.positions - oxygen, axis=1).min() > 3.5
        waters.append(("OH2", "TIP3", number, "W", oxygen))
        if hydrogens:
            toward = cytidine.select_atoms(f"name {target}")[0].position - oxygen
            toward /= np.linalg.norm(toward)
            side = np.cross(toward, (1.0, 0.0, 0.0))
            side /= np.linalg.norm(side)
            tilt = np.radians(104.5)
            waters.append(("H1", "TIP3", number, "W", oxygen + 0.96 * toward))
            waters.append(("H2", "TIP3", number, "W", oxygen + 0.96 * (np.cos(tilt) * toward + np.sin(tilt) * side)))
    path = tmp_path / "hydrated.pdb"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _with_cytidine(cytidine, waters).atoms.write(str(path))
    result, _ = _analyze(str(path), include_waters=True)
    parts = {}
    for interaction in result.interactions:
        ends = {end.name: end for end in (interaction.endpoint1, interaction.endpoint2)}
        assert interaction.interaction_type == InteractionType.HBOND
        parts[ends["TIP3"].number] = ends["CYT"].part
    assert parts == {101: "bb", 102: "su", 103: "bs"}


@pytest.mark.parametrize("hydrogen", ["HO5'", "H5T"])
def test_a_terminal_hydroxyl_donates_and_a_linked_one_does_not(hydrogen):
    def universe(names, positions):
        built = mda.Universe.empty(
            len(names), n_residues=2, atom_resindex=[0] * (len(names) - 1) + [1], trajectory=True
        )
        built.add_TopologyAttr("names", names)
        built.add_TopologyAttr("resnames", ["G5", "ASN"])
        built.add_TopologyAttr("resids", [1, 2])
        built.atoms.positions = np.asarray(positions, dtype=float)
        return built

    terminal = universe(["O5'", hydrogen, "OD1"], [(0, 0, 0), (0.96, 0, 0), (2.8, 0, 0)])
    found = HydrogenBondDetector().detect(1, 2, terminal)
    assert found and found[0].endpoint1.part == "bb"
    # A linked O5' (bonded to P) has no hydrogen.
    linked = universe(["O5'", "P", "OD1"], [(0, 0, 0), (-1.6, 0, 0), (2.8, 0, 0)])
    assert HydrogenBondDetector().detect(1, 2, linked) is None


def test_a_trajectory_with_terminal_rna_names_uses_the_detailed_path(rna, tmp_path):
    single = mda.Universe(_rna_pdb(rna, tmp_path / "frame.pdb", "gromacs"))
    trajectory = tmp_path / "two_frames.pdb"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with mda.Writer(str(trajectory), n_atoms=len(single.atoms), multiframe=True) as writer:
            for _ in range(2):
                writer.write(single.atoms)
    result, messages = _analyze(str(trajectory))
    assert any("Fast nucleic-acid chemistry is not yet implemented" in message for message in messages)
    assert _pairs(result, InteractionType.BASE_PAIR) == BASE_PAIRS


def test_kin_aligns_rna_across_names_and_numbering(rna, tmp_path):
    from kinship.kin.kin_network import KINNetwork

    paths = [
        _rna_pdb(rna, tmp_path / "charmm.pdb"),
        _rna_pdb(rna, tmp_path / "amber.pdb", "amber", offset=100),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kin = KINNetwork.from_structures(paths, names=["charmm", "amber"])
    assert kin.metadata["alignment_method"] == "nucleic acid: pairwise"
    shared_pairs = {
        contact.pdb_positions["charmm"]: contact.pdb_positions["amber"]
        for contact in kin.shared_contacts()
        if set(contact.interaction_types.values()) == {"basepair"}
    }
    assert shared_pairs == {(first, second): (first + 100, second + 100) for first, second in BASE_PAIRS}


def test_subtract_measures_a_broken_base_pair_between_bases(rna, tmp_path):
    from kinship.kin.kin_network import KINNetwork

    # C23 pulled 3 Å away: the G1–C23 pair breaks in the second structure.
    paths = [
        _rna_pdb(rna, tmp_path / "paired.pdb"),
        _rna_pdb(rna, tmp_path / "broken.pdb", "amber", offset=100, shift={23: (3.0, 0.0, 0.0)}),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kin = KINNetwork.from_structures(paths, names=["paired", "broken"])
        lost = kin.subtract("paired", "broken").contacts
    pair = next(item for item in lost if item["type"] == "basepair" and {item["res1"], item["res2"]} == {1, 23})
    assert pair["b_structure"] == "broken"
    # Measured between the two bases (part bs), not their sugars or phosphates.
    broken = mda.Universe(paths[1])
    guanine = DEFAULT_CHEMISTRY.get("G")
    sugar_phosphate = " ".join(sorted(guanine.backbone_atoms | guanine.sugar_atoms))
    bases = [
        broken.select_atoms(f"resid {number} and not name H* and not name {sugar_phosphate}").positions
        for number in (101, 123)
    ]
    closest = np.linalg.norm(bases[0][:, None] - bases[1][None], axis=2).min()
    assert pair["b_distance"] == pytest.approx(closest, abs=1e-3)


def test_subtract_measures_a_broken_sugar_hbond_between_sugars(rna, tmp_path):
    from kinship.kin.kin_network import KINNetwork

    # C4 moved 3 Å: the 2'-hydroxyl of A3 no longer reaches the O4' of C4.
    paths = [
        _rna_pdb(rna, tmp_path / "bonded.pdb"),
        _rna_pdb(rna, tmp_path / "broken.pdb", "amber", offset=100, shift={4: (0.0, -3.0, 0.0)}),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kin = KINNetwork.from_structures(paths, names=["bonded", "broken"])
        lost = kin.subtract("bonded", "broken").contacts
    hbond = next(item for item in lost if item["type"] == "hbond" and {item["res1"], item["res2"]} == {3, 4})
    assert (hbond["res1_part"], hbond["res2_part"]) == ("su", "su")
    # Measured between the two sugars, which here differs from the closest heavy atoms.
    broken = mda.Universe(paths[1])
    sugar = " ".join(sorted(DEFAULT_CHEMISTRY.get("A").sugar_atoms))

    def closest(clause):
        first, second = (
            broken.select_atoms(f"resid {number} and not name H* and {clause}").positions
            for number in (103, 104)
        )
        return np.linalg.norm(first[:, None] - second[None], axis=2).min()

    assert hbond["b_distance"] == pytest.approx(closest(f"name {sugar}"), abs=1e-3)
    assert hbond["b_distance"] > closest("all") + 0.5


@pytest.mark.parametrize("parts, same", [(("bs", "bs"), True), (("bs", "wc"), True), (("bb", "bs"), False), (("su", "su"), False)])
def test_base_packing_matches_hydrophobic_and_vdw_like_side_chains(parts, same):
    from kinship.kin._msa_subtract import _same_packing_contact

    # A thymine-methyl hydrophobic contact in one structure is the same
    # contact as a base–base van der Waals contact in the other.
    key = (1, 2, "hydrophobic")
    records_a = {key: {"type": "hydrophobic", "res1_part": "bs", "res2_part": "bs"}}
    records_b = {(1, 2, "vdw"): {"type": "vdw", "res1_part": parts[0], "res2_part": parts[1]}}
    assert _same_packing_contact(key, records_a, records_b) is same
