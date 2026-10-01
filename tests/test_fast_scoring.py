"""Unit tests for fast-path pair scoring (Python fallback vs Cython kernel)."""

import pytest
import numpy as np

from kinship.contacts.fast.scoring import (
    _score_pairs_cython,
    pack_residue_ranges,
    score_packed_pairs,
    score_packed_pairs_python,
)
from kinship.contacts.scorers import BinaryScorer, SigmoidScorer


def _toy_packed():
    residue_ranges = {
        1: np.array([0, 1], dtype=np.int64),
        2: np.array([2], dtype=np.int64),
        5: np.array([3, 4], dtype=np.int64),
        10: np.array([5], dtype=np.int64),
    }
    residue_ids = [1, 2, 5, 10]
    protein_resids = [1, 2, 5]
    return pack_residue_ranges(residue_ids, residue_ranges, protein_resids)


def _toy_distances():
    # 6 heavy atoms. Residues 1 and 2 are sequence-adjacent (sep < 3).
    distances = np.full((6, 6), 20.0, dtype=np.float64)
    np.fill_diagonal(distances, 0.0)
    distances[0, 3] = distances[3, 0] = 3.5
    distances[1, 4] = distances[4, 1] = 4.2
    distances[2, 5] = distances[5, 2] = 5.0
    distances[0, 2] = distances[2, 0] = 2.0
    return distances


def test_pack_residue_ranges_marks_protein_membership():
    packed = _toy_packed()
    assert list(packed.residue_ids) == [1, 2, 5, 10]
    assert list(packed.is_protein) == [1, 1, 1, 0]


def test_python_skips_close_sequence_pairs():
    packed = _toy_packed()
    first, second, scores, minima = score_packed_pairs_python(
        _toy_distances(), packed, min_sequence_separation=3, scorer=BinaryScorer()
    )
    pairs = set(zip(first.tolist(), second.tolist()))
    assert (1, 2) not in pairs
    assert (1, 5) in pairs
    assert (2, 10) in pairs


def test_binary_and_sigmoid_python_scores():
    packed = _toy_packed()
    distances = _toy_distances()
    _, _, binary_scores, binary_min = score_packed_pairs_python(
        distances, packed, 3, BinaryScorer(cutoff=4.5)
    )
    _, _, sigmoid_scores, sigmoid_min = score_packed_pairs_python(
        distances, packed, 3, SigmoidScorer()
    )
    assert binary_min.shape == sigmoid_min.shape
    assert np.any(binary_scores == 1.0)
    assert np.all(sigmoid_scores >= 0.0)


def test_cython_kernel_matches_python():
    if _score_pairs_cython is None:
        pytest.skip("Cython pair-scoring extension is not built")
    packed = _toy_packed()
    distances = _toy_distances()
    for scorer in (BinaryScorer(cutoff=4.5), SigmoidScorer()):
        py = score_packed_pairs(distances, packed, 3, scorer, use_cython=False)
        cy = score_packed_pairs(distances, packed, 3, scorer, use_cython=True)
        for left, right in zip(py, cy):
            np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-6)


def test_hbond_pairs_without_bonds(tmp_path):
    """PQR reloads have hydrogens and no bonds; indexing must not require bonds."""
    from MDAnalysis import Universe

    from kinship.contacts.fast.hbonds import determine_hbond_pairs

    pdb = tmp_path / "hbond.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00           H\n"
        "ATOM      3  O   ALA A   5       2.800   0.000   0.000  1.00  0.00           O\n"
        "ATOM      4  H1  WAT A  10      20.000  20.000  20.000  1.00  0.00           H\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    universe.add_TopologyAttr("charges", np.array([-0.4, 0.4, -0.6, 0.4]))
    universe.add_TopologyAttr("masses", np.array([14.0, 1.008, 16.0, 1.008]))
    pairs = determine_hbond_pairs(universe)
    assert (1, 5) in pairs


def test_oversized_distance_matrix_raises():
    from kinship.contacts.fast.active_region import abort_if_pairwise_matrix_too_large

    with pytest.raises(RuntimeError, match="distance matrix"):
        abort_if_pairwise_matrix_too_large(10_000, n_jobs=4, available=1_000_000)


def _return_value(value):
    return value


def _fail_worker():
    raise RuntimeError("worker failed")


def _sleep_worker():
    import time

    time.sleep(30)
    return "slow"


def _exit_worker():
    import os

    os._exit(1)


def test_parallel_failure_does_not_wait_for_other_workers():
    import time

    from kinship.contacts.fast.parallel import run_parallel

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="worker failed"):
        run_parallel([(_sleep_worker, ()), (_fail_worker, ())], n_jobs=2)
    assert time.monotonic() - started < 12


def test_parallel_dead_worker_stops_the_parent():
    import time

    from kinship.contacts.fast.parallel import run_parallel

    started = time.monotonic()
    with pytest.raises(Exception) as caught:
        run_parallel([(_sleep_worker, ()), (_exit_worker, ())], n_jobs=2)
    assert time.monotonic() - started < 12
    message = str(caught.value).lower()
    assert "worker" in message or "terminated" in message or "died" in message


def test_parallel_returns_results_in_order():
    from kinship.contacts.fast.parallel import run_parallel

    assert run_parallel([(_return_value, (1,)), (_return_value, (2,))], n_jobs=2) == [1, 2]
    assert run_parallel([(_return_value, ("only",))], n_jobs=4) == ["only"]


def test_parallel_prints_worker_status(capsys, tmp_path):
    from kinship.contacts.fast.parallel import run_parallel

    run_parallel(
        [(_return_value, (1,)), (_return_value, (2,))],
        n_jobs=2,
        status_dir=str(tmp_path),
    )
    message = capsys.readouterr().out
    assert "Initiating 2 parallelized workers" in message
    assert f"Writing intermediate files to {tmp_path}" in message
    assert "Halting parallelized workers" in message
    assert "SystemExit" not in message


def test_active_region_limits_waters_and_memory_guard(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.active_region import (
        active_region_selections,
        pairwise_matrix_exceeds_memory,
    )

    pdb = tmp_path / "site.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   2       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  O   WAT A  10       1.000   1.000   0.000  1.00  0.00           O\n"
        "ATOM      4  O   WAT A  11      40.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    protein_sel, water_sel, _ = active_region_selections(
        universe, "resid 1", 8.0, use_com=False, water_names=["WAT"]
    )
    assert set(universe.select_atoms(water_sel).resids) == {10}
    assert 1 in set(universe.select_atoms(protein_sel).resids)
    assert pairwise_matrix_exceeds_memory(10_000, n_jobs=4, available=1_000_000)
    assert not pairwise_matrix_exceeds_memory(10, n_jobs=1, available=10**12)

    from kinship.contacts.fast.active_region import (
        MAX_WATER_MOLECULES,
        abort_if_too_many_waters,
        water_molecule_count,
    )

    # An 8 Å sphere is well under the cap; a solvent box is not.
    abort_if_too_many_waters(water_molecule_count(universe.select_atoms(water_sel)))
    abort_if_too_many_waters(500)
    try:
        abort_if_too_many_waters(MAX_WATER_MOLECULES + 1)
    except RuntimeError as exc:
        assert "kinship/contacts/constants.py" in str(exc)
    else:
        raise AssertionError("expected the water-count guard to stop")


def test_clustered_density_uses_active_region_waters(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.active_region import active_region_selections
    from kinship.watcon.density import compute_density_sites

    pdb = tmp_path / "site.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O   WAT A  10       1.000   1.000   0.000  1.00  0.00           O\n"
        "ATOM      3  O   WAT A  11      40.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    _, water_sel, _ = active_region_selections(
        universe, "resid 1", 8.0, use_com=False, water_names=["WAT"]
    )
    result = compute_density_sites(
        universe,
        ["WAT"],
        water_selection=f"({water_sel}) and name O*",
        alignment_selection="protein and name CA",
        threshold=0.0,
    )
    assert len(result.water_ids) == 1
    assert int(result.water_ids[0]) == 10


def _universe_with_dcd(pdb, coordinates):
    from MDAnalysis import Universe
    from MDAnalysis.coordinates.DCD import DCDWriter

    universe = Universe(str(pdb))
    trajectory = pdb.with_suffix(".dcd")
    with DCDWriter(str(trajectory), coordinates.shape[1]) as writer:
        for frame in coordinates:
            universe.atoms.positions = frame
            writer.write(universe)
    return Universe(str(pdb), str(trajectory))


def test_persistent_shell_water_is_a_density_site(tmp_path):
    """One water that stays in the active-region shell is a site.

    Its average count on a 1 Å grid is 1, which the old cutoff of 1.5 dropped.
    """
    import numpy as np

    from kinship.contacts.fast.active_region import active_region_selections
    from kinship.watcon.density import compute_density_sites

    pdb = tmp_path / "static.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C   ATP A  59       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  O   WAT A  10       3.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    coordinates = np.zeros((4, 3, 3))
    coordinates[:, 2, 0] = 3.0
    universe = _universe_with_dcd(pdb, coordinates)
    _, water_sel, _ = active_region_selections(
        universe, "resname ATP", 8.0, use_com=False, water_names=["WAT"]
    )
    import warnings

    with pytest.warns(UserWarning, match="TIP3P"):
        result = compute_density_sites(
            universe,
            ["WAT"],
            water_selection=f"({water_sel}) and name O*",
            alignment_selection="protein and name CA",
            output_path=str(tmp_path / "water_density"),
            site_id_offset=1000,
        )
    assert result.metadata["water_model"] == "TIP3P"
    assert len(result.sites) == 1
    assert result.metadata["max_count"] >= 0.5
    dx_path = tmp_path / "water_density.dx"
    hotspot_path = tmp_path / "water_density.pdb"
    assert dx_path.is_file() and dx_path.stat().st_size > 0
    hotspot = hotspot_path.read_text()
    assert "WCL" in hotspot
    assert "1000" in hotspot


def test_density_grid_follows_a_moving_active_region(tmp_path):
    """Waters that follow a moving ligand are counted on every frame.

    A grid sized from the last frame plus 2 Å drops the first dwell, 30 Å away.
    """
    import numpy as np

    from kinship.contacts.fast.active_region import active_region_selections
    from kinship.watcon.density import compute_density_sites

    pdb = tmp_path / "moving.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C   ATP A  59       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  O   WAT A  10       3.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      4  O   WAT A  11      80.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    coordinates = np.zeros((4, 4, 3))
    coordinates[:, 3, 0] = 80.0
    coordinates[:2, 2, 0] = 3.0
    coordinates[2:, 1, 0] = 30.0
    coordinates[2:, 2, 0] = 33.0
    universe = _universe_with_dcd(pdb, coordinates)
    _, water_sel, _ = active_region_selections(
        universe, "resname ATP", 8.0, use_com=False, water_names=["WAT"]
    )
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        result = compute_density_sites(
            universe,
            ["WAT"],
            water_selection=f"({water_sel}) and name O*",
            alignment_selection="protein and name CA",
            threshold=0.4,
            water_model="TIP4P",
            retain_observations=False,
        )
    assert result.metadata["water_model"] == "TIP4P"
    assert not any("assuming TIP3P" in str(item.message) for item in caught)
    centers = np.asarray(list(result.centers.values()))
    assert len(centers) == 2
    assert ((np.abs(centers[:, 0] - 3.0) < 1.5).any())
    assert ((np.abs(centers[:, 0] - 33.0) < 1.5).any())
    assert result.metadata["max_count"] >= 0.4


def test_hit_log_reloads_only_contacts_that_pass(tmp_path):
    from kinship.contacts.fast.score_trace import KIND_CONTACT, HitLog, ScoreTrace, reload_kept_hits

    path = tmp_path / "hits.bin"
    log = HitLog(str(path))
    strong = ScoreTrace()
    weak = ScoreTrace()
    for frame in range(10):
        strong.add(frame, 1.0)
        weak.add(frame, 0.01)
    for frame, value in zip(*strong.drain()):
        log.write(KIND_CONTACT, 1, 2, frame, value)
    for frame, value in zip(*weak.drain()):
        log.write(KIND_CONTACT, 3, 4, frame, value)
    log.close()

    traces = {(1, 2): ScoreTrace(), (3, 4): ScoreTrace()}
    traces[(1, 2)].total = 10.0
    traces[(3, 4)].total = 0.1
    reload_kept_hits(str(path), traces, KIND_CONTACT, 0, 10)
    assert list(traces[(1, 2)].frames) == list(range(10))
    assert len(traces[(3, 4)].frames) == 0


def test_score_trace_stores_hits_not_every_frame():
    from kinship.contacts.fast.score_trace import ScoreTrace

    trace = ScoreTrace()
    trace.add(0, 0.5, 3.0)
    trace.add(4, 0.5, 2.5)
    assert trace.mean(5000) == pytest.approx(0.0002)
    assert len(trace.frames) == 2
    dense = trace.densify(5000)
    assert dense.shape == (5000,)
    assert dense[0] == pytest.approx(0.5)
    assert dense[1] == 0.0


def test_measured_minimum_allows_unscored_geometry_pair():
    from kinship.contacts.fast.result_builder import measured_minimum

    distances = {(55, 58): np.array([0.0, 4.2, 0.0])}
    assert measured_minimum((np.int64(55), np.int64(58)), distances) == pytest.approx(4.2)
    assert measured_minimum((np.int64(55), np.int64(58)), {}) == 0.0


def test_residue_ranges_include_ligand_past_the_protein(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.frame_geometry import build_residue_context

    pdb = tmp_path / "ligand.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  atp A  59       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    heavy = universe.select_atoms("not name H*")
    _, ranges, _, _, _, _ = build_residue_context(universe, heavy, 1, 1, 3)
    assert set(ranges) == {1, 59}


def test_active_region_keeps_ligand_outside_the_protein_range(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.active_region import (
        active_region_selections,
        solute_heavy_selection,
    )

    pdb = tmp_path / "ligand.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   2      30.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  C1  atp A  59       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  O   WAT A  10       2.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      5  O   WAT A  11      40.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    solute_sel, water_sel, hbond_sel = active_region_selections(
        universe, "resname atp", 8.0, use_com=False, water_names=["WAT"]
    )
    heavy = universe.select_atoms(solute_heavy_selection(solute_sel, 1, 2, [59]))
    assert set(heavy.resnames) == {"ALA", "atp"}
    assert set(heavy.resids) == {1, 59}
    assert set(universe.select_atoms(water_sel).resids) == {10}
    assert set(universe.select_atoms(hbond_sel).resids) == {1, 10, 59}


def test_clustered_ligand_contact_is_a_water_site(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.result_builder import build_fast_result
    from kinship.contacts.fast.score_trace import ScoreTrace
    from kinship.contacts.interaction_types import InteractionType

    pdb = tmp_path / "ligand.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  atp A  59       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    site = ScoreTrace()
    site.add(0, 1.0, 2.4)
    water = ScoreTrace()
    water.add(0, 1.0, 2.4)

    class _Scorer:
        name = "sigmoid"

    class _Analyzer:
        scorer = _Scorer()

        def _determine_interaction_type_fast(self, *args):
            return InteractionType.VDW

    result = build_fast_result(
        analyzer=_Analyzer(),
        universe=universe,
        source_file=str(pdb),
        first_res=1,
        last_res=1,
        n_frames=1,
        stride=1,
        trajectory_length=1,
        include_waters=True,
        water_mode="clustered",
        residue_names={1: "ALA", 59: "atp", 10: "WAT"},
        protein_resids=np.array([1, 59]),
        hbond_map={},
        all_contact_scores={(1, 10): water},
        clustered_contact_scores={(59, 1000): site},
        clustered_pair_to_water_resids={(59, 1000): {10}},
        clustered_hbond_pairs=set(),
        cluster_centers_dict={1000: np.array([2.0, 0.0, 0.0])},
        pipi_detections={},
        catpi_detections={},
    )
    names = {
        endpoint.name
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
    }
    assert names == {"atp", "WCL"}
    ligand = next(
        endpoint
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name == "atp"
    )
    assert ligand.node_id() == "atp-59-A"


def test_ligand_parser_skips_atom_record_waters(tmp_path):
    from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

    pdb = tmp_path / "frame0.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C1  LIG A  59       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  O   WAT A  10       4.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    _, protein, _ = LigandInteractionAnalyzer._parse_pdb(
        None, pdb, "LIG", binding_site_radius=10.0
    )
    assert protein.residue_ids == ["ALA-1-A"]
