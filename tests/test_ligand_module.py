#!/usr/bin/env python
"""
Test script for KINSHIP ligand interaction module.

Note: Full AP-Net integration tests require external data files.
These tests verify basic class functionality.
"""

import pytest
import numpy as np
from kinship.ligand import InteractionClassifier, SAPTComponents
from kinship.contacts import InteractionType


class TestInteractionClassifier:
    """Tests for the interaction classifier."""
    
    def test_classifier_initialization(self):
        """Test creating an InteractionClassifier."""
        classifier = InteractionClassifier()
        assert classifier is not None
    
    def test_classify_simple(self):
        """Test simple classification of SAPT components."""
        classifier = InteractionClassifier()
        
        # Test salt bridge (strong electrostatic)
        sapt = SAPTComponents(elst=-5.0, exch=2.0, ind=-1.0, disp=-0.5)
        result = classifier.classify_simple(sapt, 'N', 'O', 3.0)
        
        # Should be some type of interaction
        assert result in [InteractionType.SALT_BRIDGE, InteractionType.HBOND]
    
    def test_classify_hydrophobic(self):
        """Test classification of hydrophobic interactions."""
        classifier = InteractionClassifier()
        
        # Weak interactions dominated by dispersion
        sapt = SAPTComponents(elst=-0.3, exch=0.5, ind=-0.2, disp=-1.5)
        result = classifier.classify_simple(sapt, 'C', 'C', 4.0)
        
        # Should be hydrophobic or other
        assert result in [InteractionType.HYDROPHOBIC, InteractionType.VDW]
    
    def test_classify_vdw(self):
        """Test classification of van der Waals interactions."""
        classifier = InteractionClassifier()
        
        # Very weak interactions
        sapt = SAPTComponents(elst=-0.2, exch=0.1, ind=-0.1, disp=-0.3)
        result = classifier.classify_simple(sapt, 'C', 'N', 4.5)
        
        # Should be VDW or other
        assert result in [InteractionType.VDW, InteractionType.HYDROPHOBIC]


class TestSAPTComponents:
    """Tests for SAPT energy components."""
    
    def test_sapt_initialization(self):
        """Test creating SAPT components."""
        sapt = SAPTComponents(elst=-5.0, exch=2.0, ind=-1.0, disp=-0.5)
        
        assert sapt.elst == -5.0
        assert sapt.exch == 2.0
        assert sapt.ind == -1.0
        assert sapt.disp == -0.5
    
    def test_sapt_total_energy(self):
        """Test total energy calculation."""
        sapt = SAPTComponents(elst=-5.0, exch=2.0, ind=-1.0, disp=-0.5)
        
        expected_total = -5.0 + 2.0 - 1.0 - 0.5  # = -4.5
        assert abs(sapt.total - expected_total) < 0.001


class TestLigandModuleImports:
    """Test that ligand module imports correctly."""
    
    def test_apnet_predictor_import(self):
        """Test that APNetPredictor can be imported."""
        from kinship.ligand import APNetPredictor
        assert APNetPredictor is not None
    
    def test_ligand_analyzer_import(self):
        """Test that LigandInteractionAnalyzer can be imported."""
        from kinship.ligand import LigandInteractionAnalyzer
        assert LigandInteractionAnalyzer is not None

    def test_default_apnet_models_live_beside_the_package(self):
        from kinship.ligand.apnet_predictor import default_apnet_model_dir

        models = default_apnet_model_dir()
        assert models.name == "models"
        assert models.parent.name == "AP-Net"
        assert (models / "Elst_paper1").is_dir()
    
    def test_interaction_classifier_import(self):
        """Test that InteractionClassifier can be imported."""
        from kinship.ligand import InteractionClassifier
        assert InteractionClassifier is not None


def _sapt_result(**metadata):
    from kinship.ligand.ligand_analyzer import LigandInteractionResult, ResidueInteraction

    def residue(residue_id, ligand_atom, protein_atom, elst, exch, ind, disp):
        return ResidueInteraction(
            residue_id=residue_id,
            interaction_type=InteractionType.HBOND,
            total_energy=elst + exch + ind + disp,
            elst=elst,
            exch=exch,
            ind=ind,
            disp=disp,
            n_atom_pairs=4,
            distance=2.9,
            ligand_atom=ligand_atom,
            protein_atom=protein_atom,
        )

    contacts = [
        residue("ARG-221-A", "O1", "NH1", -8.0, 3.0, -1.5, -1.0),
        residue("PHE-182-A", "C5", "CZ", -0.3, 0.8, -0.1, -2.5),
        residue("GLY-220-A", "C2", "CA", -0.1, 0.0, 0.0, -0.2),  # below min_energy
    ]
    return LigandInteractionResult(
        ligand_name="Inhibitor",
        protein_name="ptp1b",
        residue_interactions=contacts,
        total_elst=-8.4,
        total_exch=3.8,
        total_ind=-1.6,
        total_disp=-3.7,
        metadata={"ligand_resname": "LIG", **metadata},
    )


class TestLigandSaptVisualization:
    def test_scale_runs_red_gray_blue_and_clamps(self):
        from kinship.visualization.pymol_export import (
            SAPT_ATTRACTIVE_RGB,
            SAPT_REPULSIVE_RGB,
            SAPT_ZERO_RGB,
            sapt_energy_rgb,
        )

        assert sapt_energy_rgb(-5.0) == SAPT_ATTRACTIVE_RGB
        assert sapt_energy_rgb(-50.0) == SAPT_ATTRACTIVE_RGB
        assert sapt_energy_rgb(0.0) == SAPT_ZERO_RGB
        assert sapt_energy_rgb(12.0) == SAPT_REPULSIVE_RGB
        assert sapt_energy_rgb(-2.5) == (0.825, 0.475, 0.475)

    def test_one_script_per_component_colors_residues_and_ligand_atoms(self, tmp_path):
        result = _sapt_result(ligand_residue_ids=["LIG-301-A"])
        result.ligand_atom_energies = {
            "O1": {"elst": -4.0, "exch": 1.0, "ind": -0.5, "disp": -0.5},
        }
        paths = result.visualize(tmp_path / "site.pml")

        assert set(paths) == {"elst", "exch", "ind", "disp", "total"}
        assert paths["elst"].name == "site_sapt_elst.pml"
        elst = paths["elst"].read_text()
        assert elst.startswith("# Score: SAPT0 electrostatics (kcal/mol): red = -5")
        assert "# Interaction energy: -8.4 kcal/mol" in elst
        assert "color sapt_zero\n" in elst
        # ARG-221 elst -8.0 is past the scale, so full red.
        assert "set_color sapt_elst_r1, [0.8, 0.1, 0.1]" in elst
        assert "color sapt_elst_r1, resi 221 and resn ARG and chain A" in elst
        # Ligand O1 elst -4.0, and its hydrogens follow it.
        assert "set_color sapt_elst_l1, [0.81, 0.25, 0.25]" in elst
        assert 'or (hydro and neighbor (resi 301 and resn LIG and name "O1"))' in elst

        # Zoom on the ligand; nearby residues as sticks without nonpolar H.
        assert "sele sapt_nearby, byres (sapt_site within 5 of (resi 301 and resn LIG))" in elst
        assert "show sticks, sapt_nearby" in elst
        assert "hide sticks, sapt_nearby and hydro and neighbor elem C" in elst
        assert elst.rstrip().endswith("zoom resi 301 and resn LIG, 5")

        # Exchange is repulsive: ARG-221 exch +3.0 is blue.
        assert "set_color sapt_exch_r1, [0.4, 0.4, 0.85]" in paths["exch"].read_text()

    def test_components_and_scale_are_options(self, tmp_path):
        result = _sapt_result(ligand_residue_ids=["LIG-301-A"])
        paths = result.visualize(
            tmp_path / "site.pml", components=["total"], scale=10.0, nearby=4.0
        )
        assert list(paths) == ["total"]
        assert "red = -10" in paths["total"].read_text()
        assert "zoom resi 301 and resn LIG, 4" in paths["total"].read_text()
        with pytest.raises(ValueError, match="components"):
            result.visualize(tmp_path / "site.pml", components=["dominant"])

    def test_ambiguous_ligand_residue_needs_a_number(self, tmp_path):
        result = _sapt_result(ligand_residue_ids=["LIG-301-A", "LIG-302-B"])
        with pytest.raises(ValueError, match="ligand_resnum"):
            result.visualize(tmp_path / "site.pml")
        paths = result.visualize(tmp_path / "site.pml", ligand_resnum=302)
        assert "show sticks, resi 302 and resn LIG" in paths["total"].read_text()

    def test_energy_maps_keep_repulsive_residues_and_fold_hydrogens(self):
        from kinship.ligand.apnet_predictor import AtomPairEnergy, MoleculeData
        from kinship.ligand.ligand_analyzer import _energy_maps

        ligand = MoleculeData(
            coordinates=np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]),
            atomic_numbers=np.array([8, 1]),
            atom_names=["O1", "H1"],
        )
        protein = MoleculeData(
            coordinates=np.zeros((2, 3)),
            atomic_numbers=np.array([8, 6]),
            atom_names=["OD1", "CB"],
            residue_ids=["ASP-48-A", "LEU-50-A"],
        )

        def pair(a, b, elst, exch):
            return AtomPairEnergy(a, b, "?", "?", 3.0, elst, exch, 0.0, 0.0)

        pairs = [pair(0, 0, -2.0, 0.5), pair(1, 0, -3.0, 0.2), pair(0, 1, 0.4, 0.6)]
        residues, atoms = _energy_maps(pairs, ligand, protein, {})

        assert residues["ASP-48-A"]["elst"] == pytest.approx(-5.0)
        assert residues["LEU-50-A"]["elst"] == pytest.approx(0.4)  # repulsive, still kept
        assert list(atoms) == ["O1"]
        assert atoms["O1"]["elst"] == pytest.approx(-4.6)
        assert atoms["O1"]["exch"] == pytest.approx(1.3)

    def test_parser_records_ligand_residue(self, tmp_path):
        from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

        pdb = tmp_path / "complex.pdb"
        pdb.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            "HETATM    2  C1  LIG B 301       3.000   0.000   0.000  1.00  0.00           C\n"
            "END\n"
        )
        ligand, _, _ = LigandInteractionAnalyzer._parse_pdb(None, pdb, "LIG")
        assert ligand.residue_ids == ["LIG-301-B"]


def _pdb_line(record, serial, name, resname, chain, resid, x, element):
    return (
        f"{record:<6}{serial:>5} {name:<4} {resname:>3} {chain}{resid:>4}    "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2}\n"
    )


class TestAPNetIgnoredAtoms:
    def _parse(self, tmp_path, lines):
        from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

        pdb = tmp_path / "complex.pdb"
        pdb.write_text("".join(lines) + "END\n")
        return LigandInteractionAnalyzer._parse_pdb(None, pdb, "LIG")

    def test_unsupported_ligand_and_protein_atoms_warn(self, tmp_path):
        from kinship.ligand.apnet_predictor import APNetIgnoredAtomsWarning

        lines = [
            _pdb_line("ATOM", 1, "CA", "SEP", "A", 1, 0.0, "C"),
            _pdb_line("ATOM", 2, "P", "SEP", "A", 1, 1.0, "P"),
            _pdb_line("ATOM", 3, "P", "SEP", "A", 2, 40.0, "P"),  # outside the site
            _pdb_line("HETATM", 4, "C1", "LIG", "B", 301, 3.0, "C"),
            _pdb_line("HETATM", 5, "P1", "LIG", "B", 301, 4.0, "P"),
            _pdb_line("HETATM", 6, "CL1", "LIG", "B", 301, 5.0, "CL"),
        ]
        with pytest.warns(APNetIgnoredAtomsWarning) as caught:
            ligand, protein, _ = self._parse(tmp_path, lines)

        message = str(caught[0].message)
        assert "AP-Net IGNORED ATOMS" in message
        assert "2 of 3 LIG atoms: P1 (P), CL1 (CL)" in message
        assert "1 binding-site protein atoms: SEP-1-A P (P)" in message
        assert ligand.atom_names == ["C1"]
        assert ligand.ignored_atoms == ["P1 (P)", "CL1 (CL)"]
        assert protein.ignored_atoms == ["SEP-1-A P (P)"]

    def test_blank_element_is_reported(self, tmp_path):
        from kinship.ligand.apnet_predictor import APNetIgnoredAtomsWarning

        lines = [
            _pdb_line("ATOM", 1, "CA", "ALA", "A", 1, 0.0, "C"),
            _pdb_line("HETATM", 2, "C1", "LIG", "B", 301, 3.0, "C"),
            _pdb_line("HETATM", 3, "ZZ9", "LIG", "B", 301, 4.0, ""),
        ]
        with pytest.warns(APNetIgnoredAtomsWarning, match="ZZ9"):
            ligand, _, _ = self._parse(tmp_path, lines)
        assert ligand.atom_names == ["C1"]

    def test_ligand_with_no_supported_atoms_is_an_error(self, tmp_path):
        lines = [
            _pdb_line("ATOM", 1, "CA", "ALA", "A", 1, 0.0, "C"),
            _pdb_line("HETATM", 2, "FE", "LIG", "B", 301, 2.0, "FE"),
        ]
        with pytest.raises(ValueError, match="No LIG atom has an element AP-Net can model"):
            self._parse(tmp_path, lines)

    def test_supported_structure_does_not_warn(self, tmp_path):
        import warnings

        lines = [
            _pdb_line("ATOM", 1, "CA", "ALA", "A", 1, 0.0, "C"),
            _pdb_line("HETATM", 2, "O1", "LIG", "B", 301, 3.0, "O"),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ligand, protein, _ = self._parse(tmp_path, lines)
        assert ligand.ignored_atoms == [] and protein.ignored_atoms == []

    def test_summary_shows_ignored_atoms(self):
        result = _sapt_result(ignored_ligand_atoms=["P1 (P)"], ignored_protein_atoms=[])
        summary = result.summary()
        assert "WARNING: AP-Net ignored atoms" in summary
        assert "Ligand:  P1 (P)" in summary
        assert "WARNING" not in _sapt_result().summary()


class TestProteinSelection:
    """Molecule B is protein, decided by residue rather than ATOM/HETATM record."""

    def _parse(self, tmp_path, lines):
        from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

        pdb = tmp_path / "complex.pdb"
        pdb.write_text("".join(lines) + "END\n")
        return LigandInteractionAnalyzer._parse_pdb(None, pdb, "LIG")

    def _complex(self, record):
        """Protein, modified residues, a cofactor, an ion, and a water near LIG."""
        return [
            _pdb_line("ATOM", 1, "CA", "ALA", "A", 1, 0.0, "C"),
            # Modified amino acids: PTR is a known name, MSE only has a backbone.
            _pdb_line(record, 2, "CA", "PTR", "A", 2, 1.0, "C"),
            _pdb_line(record, 3, "N", "MSE", "A", 3, 2.0, "N"),
            _pdb_line(record, 4, "CA", "MSE", "A", 3, 2.5, "C"),
            _pdb_line(record, 5, "C", "MSE", "A", 3, 3.0, "C"),
            _pdb_line(record, 6, "C4N", "NAP", "A", 400, 4.0, "C"),
            _pdb_line(record, 7, "NA", "NA", "A", 500, 5.0, "NA"),
            _pdb_line(record, 8, "C1", "NAP", "A", 401, 60.0, "C"),  # far away
            _pdb_line(record, 9, "O", "HOH", "A", 600, 6.0, "O"),
            _pdb_line("HETATM", 10, "C1", "LIG", "B", 301, 3.5, "C"),
        ]

    def test_rcsb_hetatm_modified_residues_are_protein(self, tmp_path):
        _, protein, _ = self._parse(tmp_path, self._complex("HETATM"))
        assert sorted(set(protein.residue_ids)) == ["ALA-1-A", "MSE-3-A", "PTR-2-A"]
        assert protein.excluded_residues == ["NAP-400-A", "NA-500-A"]

    def test_prmtop_atom_records_still_leave_out_ions_and_cofactors(self, tmp_path):
        import warnings

        with warnings.catch_warnings():
            # The Na+ is left out as non-protein, so it is not an ignored atom.
            warnings.simplefilter("error")
            _, protein, _ = self._parse(tmp_path, self._complex("ATOM"))
        assert sorted(set(protein.residue_ids)) == ["ALA-1-A", "MSE-3-A", "PTR-2-A"]
        assert protein.excluded_residues == ["NAP-400-A", "NA-500-A"]

    def test_summary_lists_excluded_residues(self):
        result = _sapt_result(excluded_residues=["NAP-400-A", "NA-500-A"])
        assert "Not protein, left out of the energies: NAP-400-A, NA-500-A" in result.summary()


def test_contact_dashes_use_the_same_sapt_scale(tmp_path):
    from kinship.visualization import export_interactions_to_pymol

    result = _sapt_result(ligand_residue_ids=["LIG-301-A"])
    contacts = result.to_contact_result()
    output = tmp_path / "dashes.pml"
    export_interactions_to_pymol(contacts.interactions, output, ligand_color_by="exch")
    script = output.read_text()
    assert "# Ligand dash color: SAPT0 exchange" in script
    assert "set_color sapt_interaction1, [0.4, 0.4, 0.85]" in script
    assert "set dash_color, sapt_interaction1, interaction1" in script

    with pytest.raises(ValueError, match="ligand_color_by"):
        export_interactions_to_pymol([], tmp_path / "x.pml", ligand_color_by="dominant")


def _multiframe_pdb(path, n_frames, extra=()):
    """ALA, a LIG copy at resid 301, a second LIG copy, and a water, per frame."""
    atoms = [
        ("ATOM", 1, "CA", "ALA", "A", 1, 0.0, "C"),
        ("HETATM", 2, "C1", "LIG", "B", 301, 3.0, "C"),
        ("HETATM", 3, "C1", "LIG", "B", 302, 4.0, "C"),
        ("HETATM", 4, "O", "HOH", "W", 600, 5.0, "O"),
        *extra,
    ]
    text = ""
    for frame in range(n_frames):
        text += f"MODEL     {frame + 1:>4}\n"
        for record, serial, name, resname, chain, resid, x, element in atoms:
            text += _pdb_line(record, serial, name, resname, chain, resid, x + 0.1 * frame, element)
        text += "ENDMDL\n"
    path.write_text(text + "END\n")
    return path


class TestLigandTrajectory:
    """analyze_trajectory with analyze_pdb replaced, so AP-Net is not run."""

    def _analyzer(self, energies_by_frame, seen=None):
        """Analyzer whose analyze_pdb returns ``energies_by_frame[frame]``."""
        import re
        from kinship.ligand.ligand_analyzer import (
            LigandInteractionAnalyzer,
            LigandInteractionResult,
            ResidueInteraction,
        )

        analyzer = object.__new__(LigandInteractionAnalyzer)
        analyzer.energy_threshold = -0.1

        def analyze_pdb(pdb, ligand_resname, **kwargs):
            frame = int(re.search(r"frame_(\d+)", str(pdb)).group(1))
            if seen is not None:
                seen["ligand_resid"] = kwargs.get("ligand_resid")
                from MDAnalysis import Universe
                seen[frame] = [
                    (r.resname, int(r.resid)) for r in Universe(str(pdb)).residues
                ]
            energies = energies_by_frame[frame]
            contacts = [
                ResidueInteraction(
                    residue_id=residue_id,
                    interaction_type=InteractionType.HBOND,
                    total_energy=sum(terms.values()),
                    n_atom_pairs=2,
                    distance=2.8 + frame,
                    ligand_atom="O1",
                    protein_atom="NH1",
                    **terms,
                )
                for residue_id, terms in energies.items()
                if sum(terms.values()) <= -0.1
            ]
            return LigandInteractionResult(
                ligand_name=ligand_resname,
                protein_name="frame",
                residue_interactions=contacts,
                total_elst=sum(t["elst"] for t in energies.values()),
                total_exch=sum(t["exch"] for t in energies.values()),
                total_ind=0.0,
                total_disp=0.0,
                residue_energies=energies,
                ligand_atom_energies={"O1": {"elst": -1.0, "exch": 0.0, "ind": 0.0, "disp": 0.0}},
                metadata={
                    "ligand_resname": ligand_resname,
                    "ligand_residue_ids": [f"{ligand_resname}-301-B"],
                    "n_ligand_atoms": 1,
                    "ignored_ligand_atoms": ["P1 (P)"],
                    "ignored_protein_atoms": [],
                    "excluded_residues": [],
                },
            )

        analyzer.analyze_pdb = analyze_pdb
        return analyzer

    @staticmethod
    def _terms(elst, exch=0.0):
        return {"elst": elst, "exch": exch, "ind": 0.0, "disp": 0.0}

    def test_absent_contacts_count_as_zero(self, tmp_path):
        from kinship.ligand.apnet_predictor import APNetIgnoredAtomsWarning

        pdb = _multiframe_pdb(tmp_path / "traj.pdb", 2)
        analyzer = self._analyzer({
            0: {"ARG-221-A": self._terms(-4.0, 1.0), "LEU-50-A": self._terms(0.2)},
            1: {"LEU-50-A": self._terms(0.4)},
        })
        with pytest.warns(APNetIgnoredAtomsWarning) as caught:
            result = analyzer.analyze_trajectory(pdb, pdb, "LIG", ligand_resid=301, verbose=False)
        apnet = [w for w in caught if issubclass(w.category, APNetIgnoredAtomsWarning)]
        assert len(apnet) == 1  # once for the trajectory, not per frame
        assert "(2 frames)" in str(apnet[0].message)

        # ARG is a contact only in frame 0: (-3.0 + 0) / 2.
        (arg,) = result.residue_interactions
        assert arg.residue_id == "ARG-221-A"
        assert arg.total_energy == pytest.approx(-1.5)
        assert arg.elst == pytest.approx(-2.0) and arg.exch == pytest.approx(0.5)
        assert arg.occupancy == pytest.approx(0.5)
        assert arg.interaction_type == InteractionType.HBOND
        assert arg.distance == pytest.approx(2.8)
        assert result.total_elst == pytest.approx((-3.8 + 0.4) / 2)

        # Repulsive residues stay in the means used for coloring.
        assert result.residue_energies["LEU-50-A"]["elst"] == pytest.approx(0.3)

        table = result.frame_energies.set_index(["frame", "residue"])
        assert table.loc[(1, "ARG-221-A"), "total"] == 0.0
        assert table.loc[(1, "ARG-221-A"), "interaction_type"] is None
        assert result.metadata["frames"] == [0, 1]
        assert "Mean over 2 frames (stride 1)" in result.summary()
        assert "50% of frames" in result.summary()

        contacts = result.to_contact_result(min_energy=-0.5)
        assert contacts.n_frames == 2
        assert list(contacts.scores.iloc[:, 0]) == [1.0, 0.0]

    def test_snapshots_are_the_whole_frame_without_water(self, tmp_path):
        pdb = _multiframe_pdb(tmp_path / "traj.pdb", 3)
        seen = {}
        energies = {frame: {"ARG-221-A": self._terms(-2.0)} for frame in (0, 2)}
        analyzer = self._analyzer(energies, seen)
        with pytest.warns(Warning):
            result = analyzer.analyze_trajectory(
                pdb, pdb, "LIG", ligand_resid=301, stride=2,
                snapshot_dir=tmp_path / "snaps", verbose=False,
            )
        assert result.metadata["frames"] == [0, 2]
        assert sorted(p.name for p in (tmp_path / "snaps").iterdir()) == [
            "frame_000000.pdb", "frame_000002.pdb",
        ]
        # Both ligand copies stay in the file; only 301 is analyzed.
        assert seen[0] == [("ALA", 1), ("LIG", 301), ("LIG", 302)]
        assert seen["ligand_resid"] == 301

    def test_repeated_frame_warnings_are_shown_once(self, tmp_path):
        import warnings

        pdb = _multiframe_pdb(tmp_path / "traj.pdb", 3)
        energies = {frame: {"ARG-221-A": self._terms(-2.0)} for frame in range(3)}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._analyzer(energies).analyze_trajectory(
                pdb, pdb, "LIG", ligand_resid=301, verbose=False
            )
        unit_cell = [w for w in caught if "Unit cell dimensions not found" in str(w.message)]
        assert len(unit_cell) == 1  # MDAnalysis writes it for every frame
        assert unit_cell[0].filename.endswith("PDB.py")

    def test_several_trajectory_files_are_read_back_to_back(self, tmp_path):
        first = _multiframe_pdb(tmp_path / "run_1.pdb", 2)
        second = _multiframe_pdb(tmp_path / "run_2.pdb", 2)
        energies = {frame: {"ARG-221-A": self._terms(-2.0)} for frame in range(4)}
        with pytest.warns(Warning):
            result = self._analyzer(energies).analyze_trajectory(
                first, [first, second], "LIG", ligand_resid=301, verbose=False
            )
        assert result.metadata["frames"] == [0, 1, 2, 3]
        assert result.metadata["trajectory"] == [str(first), str(second)]
        assert result.protein_name == "run_1"

    def test_several_ligand_copies_need_a_resid(self, tmp_path):
        pdb = _multiframe_pdb(tmp_path / "traj.pdb", 1)
        with pytest.raises(ValueError, match=r"Pass ligand_resid: LIG residues found: \[301, 302\]"):
            self._analyzer({}).analyze_trajectory(pdb, pdb, "LIG", verbose=False)


def _chainless_dimer(path, n_frames=1):
    """Two monomers with the same residue numbers, a ligand, and no chain IDs."""
    atoms = [
        ("ATOM", 1, "CA", "ALA", 1, 0.0, "C"),
        ("ATOM", 2, "CA", "GLY", 2, 1.0, "C"),
        ("ATOM", 3, "CA", "ALA", 1, 2.0, "C"),
        ("ATOM", 4, "CA", "GLY", 2, 3.0, "C"),
        ("HETATM", 5, "O1", "LIG", 301, 4.0, "O"),
    ]
    text = ""
    for frame in range(n_frames):
        text += f"MODEL     {frame + 1:>4}\n"
        for record, serial, name, resname, resid, x, element in atoms:
            text += _pdb_line(record, serial, name, resname, " ", resid, x + 0.1 * frame, element)
        text += "ENDMDL\n"
    path.write_text(text + "END\n")
    return path


def _contact_analyzer_chains(path):
    """Chain per residue as ContactAnalyzer assigns them."""
    from MDAnalysis import Universe
    from kinship.preparation.prep_topology import assign_chain_ids

    universe = assign_chain_ids(Universe(str(path)))
    return [(r.resname, int(r.resid), r.atoms[0].chainID) for r in universe.residues]


def test_parser_analyzes_one_ligand_copy_and_lists_the_other(tmp_path):
    from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

    pdb = _multiframe_pdb(tmp_path / "two.pdb", 1)
    ligand, protein, _ = LigandInteractionAnalyzer._parse_pdb(
        None, pdb, "LIG", ligand_resid=301
    )
    assert ligand.residue_ids == ["LIG-301-B"]
    assert protein.residue_ids == ["ALA-1-A"]
    assert protein.excluded_residues == ["LIG-302-B"]


class TestLigandChainIDs:
    def test_analyze_pdb_uses_contact_analyzer_chains(self, tmp_path):
        from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

        pdb = _chainless_dimer(tmp_path / "dimer.pdb")
        seen = {}

        class Predictor:
            def predict_pairwise_energies(self, ligand, protein):
                seen["protein"] = protein.residue_ids
                seen["ligand"] = ligand.residue_ids
                return []

        analyzer = object.__new__(LigandInteractionAnalyzer)
        analyzer.predictor = Predictor()
        analyzer.energy_threshold = -0.1
        result = analyzer.analyze_pdb(pdb, "LIG")

        prepped = tmp_path / "dimer_prepped.pdb"
        assert result.metadata["prepped_pdb"] == str(prepped)
        assert seen["protein"] == ["ALA-1-A", "GLY-2-A", "ALA-1-B", "GLY-2-B"]
        assert seen["ligand"] == ["LIG-301-A"]
        assert _contact_analyzer_chains(pdb) == [
            ("ALA", 1, "A"), ("GLY", 2, "A"), ("ALA", 1, "B"), ("GLY", 2, "B"), ("LIG", 301, "A"),
        ]
        assert _contact_analyzer_chains(prepped) == _contact_analyzer_chains(pdb)

    def test_pdb_with_chains_is_used_as_is(self, tmp_path):
        from MDAnalysis import Universe
        from kinship.ligand.ligand_analyzer import _assign_chains

        pdb = _multiframe_pdb(tmp_path / "chains.pdb", 1)
        assert _assign_chains(Universe(str(pdb)), pdb) is None
        assert not (tmp_path / "chains_prepped.pdb").exists()

    def test_trajectory_snapshots_carry_assigned_chains(self, tmp_path):
        from MDAnalysis import Universe

        pdb = _chainless_dimer(tmp_path / "dimer.pdb", n_frames=2)
        terms = {"elst": -2.0, "exch": 0.0, "ind": 0.0, "disp": 0.0}
        analyzer = TestLigandTrajectory()._analyzer({0: {"ALA-1-B": terms}, 1: {"ALA-1-B": terms}})
        with pytest.warns(Warning):
            result = analyzer.analyze_trajectory(
                pdb, pdb, "LIG", snapshot_dir=tmp_path / "snaps", verbose=False
            )

        assert result.metadata["prepped_pdb"] == str(tmp_path / "dimer_prepped.pdb")
        snapshot = Universe(str(tmp_path / "snaps" / "frame_000001.pdb"))
        chains = [(r.resname, int(r.resid), r.atoms[0].chainID) for r in snapshot.residues]
        assert chains == _contact_analyzer_chains(pdb)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
