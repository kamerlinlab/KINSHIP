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
        assert (interaction.endpoint1.part, interaction.endpoint2.part) == ("sc", "sc")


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
    assert {stack.endpoint1.part for stack in stacks.values()} == {"sc"}


def test_hydrogen_bonds_between_nucleotides_involve_the_backbone(rna, tmp_path):
    result, _ = _analyze(_rna_pdb(rna, tmp_path / "rna.pdb"))
    hbonds = [
        interaction for interaction in result.interactions
        if interaction.interaction_type == InteractionType.HBOND
    ]
    # The 2'-hydroxyl of one nucleotide to the O4' of the next (CHARMM H2').
    assert (3, 4) in {(hbond.endpoint1.number, hbond.endpoint2.number) for hbond in hbonds}
    # Base–base hydrogen bonds are base pairs, never H-bonds.
    assert all("mc" in (hbond.endpoint1.part, hbond.endpoint2.part) for hbond in hbonds)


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
    assert found and found[0].endpoint1.part == "mc"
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
    # Measured between the two bases (part sc), not their sugars or phosphates.
    broken = mda.Universe(paths[1])
    backbone = " ".join(sorted(DEFAULT_CHEMISTRY.get("G").backbone_atoms))
    bases = [
        broken.select_atoms(f"resid {number} and not name H* and not name {backbone}").positions
        for number in (101, 123)
    ]
    closest = np.linalg.norm(bases[0][:, None] - bases[1][None], axis=2).min()
    assert pair["b_distance"] == pytest.approx(closest, abs=1e-3)
