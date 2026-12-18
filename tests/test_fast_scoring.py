"""Unit tests for the fast trajectory path."""

import pytest
import numpy as np
from MDAnalysis.lib.distances import distance_array

from kinship.contacts.fast.pairs import score_residue_pairs
from kinship.contacts.scorers import BinaryScorer, Scorer, SigmoidScorer


class _CountScorer(Scorer):
    def score(self, distance):
        return float(distance <= 5.0)

    def score_array(self, distances):
        return float(np.count_nonzero(distances <= 5.0))

    @property
    def name(self):
        return "count"


def _full_matrix_scores(positions, atom_resids, protein_resids, min_separation, scorer):
    distances = distance_array(positions, positions)
    ids = sorted(set(atom_resids.tolist()))
    expected = {}
    for index, first in enumerate(ids):
        for second in ids[index + 1:]:
            if first in protein_resids and second in protein_resids:
                if second - first < min_separation:
                    continue
            block = distances[np.ix_(atom_resids == first, atom_resids == second)]
            if block.min() <= 6.0:
                expected[(first, second)] = (scorer.score_array(block), block.min())
    return expected


@pytest.mark.parametrize(
    "scorer",
    [BinaryScorer(cutoff=4.5), SigmoidScorer(), SigmoidScorer(cutoff=8.0), _CountScorer()],
)
def test_capped_pair_scores_match_full_matrix(scorer):
    rng = np.random.default_rng(0)
    positions = rng.uniform(0, 20, size=(120, 3)).astype(np.float32)
    atom_resids = np.repeat(np.arange(1, 31), 4)
    protein_resids = set(range(1, 21))
    expected = _full_matrix_scores(positions, atom_resids, protein_resids, 3, scorer)

    first, second, scores, minima, _, _, _, _ = score_residue_pairs(
        positions, atom_resids, sorted(protein_resids), 3, scorer
    )
    assert list(zip(first.tolist(), second.tolist())) == sorted(expected)
    np.testing.assert_allclose(scores, [expected[pair][0] for pair in sorted(expected)], atol=1e-4)
    np.testing.assert_array_equal(minima, [expected[pair][1] for pair in sorted(expected)])


def test_capped_pairs_skip_sequence_neighbors_but_not_ligands():
    positions = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [2, 2, 0]], dtype=np.float32)
    atom_resids = np.array([1, 2, 59, 60])
    first, second, _, _, _, _, _, _ = score_residue_pairs(positions, atom_resids, [1, 2], 3, BinaryScorer())
    pairs = set(zip(first.tolist(), second.tolist()))
    assert (1, 2) not in pairs
    assert {(1, 59), (59, 60), (2, 60)} <= pairs


def test_hbond_pairs_without_bonds(tmp_path):
    """PQR reloads have hydrogens and no bonds; indexing must not require bonds."""
    from MDAnalysis import Universe

    from kinship.contacts.fast.hbonds import map_hbonds
    from kinship.contacts.selections import protein_selection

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
    pairs = map_hbonds(universe, protein_selection())
    assert (1, 5) in pairs


@pytest.mark.parametrize(
    "force_field, n_charge, h_charge, o_charge",
    [
        ("OPLS-AA", -0.5, 0.30, -0.5),       # backbone N and O share -0.50
        ("AMBER ff14SB", -0.4157, 0.2719, -0.5679),
        ("CHARMM36", -0.47, 0.31, -0.51),
    ],
)
def test_backbone_hbond_found_for_every_force_field(tmp_path, force_field, n_charge, h_charge, o_charge):
    """The backbone N-H donates and O accepts whatever their charges; N never accepts."""
    from MDAnalysis import Universe

    from kinship.contacts.fast.hbonds import hbond_selections, map_hbonds
    from kinship.contacts.selections import protein_selection

    pdb = tmp_path / "backbone.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00           H\n"
        "ATOM      3  O   ALA A   5       2.800   0.000   0.000  1.00  0.00           O\n"
        "ATOM      4  N   ALA A   5       8.000   0.000   0.000  1.00  0.00           N\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    universe.add_TopologyAttr("charges", np.array([n_charge, h_charge, o_charge, n_charge]))
    universe.add_TopologyAttr("masses", np.array([14.0, 1.008, 16.0, 14.0]))

    _, hydrogens, acceptors = hbond_selections(universe, protein_selection())
    assert universe.select_atoms(hydrogens).indices.tolist() == [1]
    assert universe.select_atoms(acceptors).indices.tolist() == [2]
    assert (1, 5) in map_hbonds(universe, protein_selection())


def test_tip4p_oxygen_accepts_and_virtual_site_does_not(tmp_path):
    """TIP4P puts the charge on a massless site; the oxygen is the donor and acceptor."""
    from MDAnalysis import Universe

    from kinship.contacts.fast.hbonds import hbond_selections

    pdb = tmp_path / "tip4p.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00           H\n"
        "HETATM    3  OW  SOL A   2       2.900   0.000   0.000  1.00  0.00           O\n"
        "HETATM    4  HW1 SOL A   2       3.500   0.800   0.000  1.00  0.00           H\n"
        "HETATM    5  HW2 SOL A   2       3.500  -0.800   0.000  1.00  0.00           H\n"
        "HETATM    6  MW  SOL A   2       3.050   0.000   0.000  1.00  0.00           M\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    universe.add_TopologyAttr("charges", np.array([-0.4157, 0.2719, 0.0, 0.52, 0.52, -1.04]))
    universe.add_TopologyAttr("masses", np.array([14.0, 1.008, 15.999, 1.008, 1.008, 0.0]))

    donors, _, acceptors = hbond_selections(universe, "all")
    assert universe.select_atoms(acceptors).names.tolist() == ["OW"]
    assert "MW" not in universe.select_atoms(donors).names


def test_wrapped_water_resid_does_not_merge_with_solute(tmp_path):
    from MDAnalysis import Universe

    from kinship.core.constants import WATER_CONTACT_ID_BASE
    from kinship.contacts.fast.water import water_atom_contact_ids

    pdb = tmp_path / "wrap.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O   WAT A   1       3.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    protein = universe.select_atoms("protein")
    water = universe.select_atoms("resname WAT")
    ids = np.concatenate((protein.resids, water_atom_contact_ids(water)))
    assert ids[0] == 1
    assert ids[1] == WATER_CONTACT_ID_BASE + int(water[0].resindex)
    assert ids[0] != ids[1]


def test_water_endpoint_uses_topology_resid_not_internal_id(tmp_path):
    from MDAnalysis import Universe

    from kinship.core.constants import WATER_CONTACT_ID_BASE
    from kinship.contacts.fast.hits import PairTrace
    from kinship.contacts.fast.result_builder import build_fast_result
    from kinship.visualization.pymol_export import _endpoint_selection

    pdb = tmp_path / "wrap.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O   WAT A   1       3.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    water = universe.select_atoms("resname WAT")[0]
    water_contact = WATER_CONTACT_ID_BASE + int(water.resindex)
    contact = PairTrace(1.0, 3.0, np.array([1.0], dtype=np.float32))

    class _Scorer:
        name = "sigmoid"

    class _Analyzer:
        scorer = _Scorer()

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
        water_mode="individual",
        residue_names={1: "ALA", water_contact: "WAT"},
        protein_resids=np.array([1]),
        hbond_map={},
        all_contact_scores={(1, water_contact): contact},
        clustered_contact_scores={},
        clustered_pair_to_water_resids={},
        clustered_hbond_pairs=set(),
        cluster_centers_dict={},
        pipi_detections={},
        catpi_detections={},
    )
    water_endpoint = next(
        endpoint
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name == "WAT"
    )
    assert water_endpoint.number == 1
    assert water_endpoint.water_info["water_id"] == 1
    assert "1000000" not in "".join(result.scores.columns)
    assert "resi 1" in _endpoint_selection(water_endpoint)
    assert "1000001" not in _endpoint_selection(water_endpoint)


def test_contact_presence_marks_each_frame_across_blocks():
    from kinship.core.interaction import Interaction
    from kinship.contacts.fast.result_builder import ContactPresence
    from kinship.core.interaction_types import InteractionType
    from kinship.core.endpoints import Endpoint

    first = Interaction(
        Endpoint.from_residue("ALA", 1),
        Endpoint.from_residue("VAL", 10),
        InteractionType.VDW,
    )
    second = Interaction(
        Endpoint.from_residue("ALA", 1),
        Endpoint.from_residue("LEU", 20),
        InteractionType.HBOND,
    )
    early, late = ContactPresence(), ContactPresence()
    early.add(0, [first])
    early.add(1, [first, second, first])   # a contact found twice on a frame counts once
    late.add(2, [])
    late.add(3, [second])
    early.update(late)

    interactions = early.interactions()
    matrix = early.scores(4)
    assert len(interactions) == 2
    assert matrix.shape == (4, 2)
    assert matrix[first.key.to_token()].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert matrix[second.key.to_token()].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_density_alignment_leaves_the_caller_universe(tmp_path):
    from MDAnalysis import Universe

    from kinship.water.density import compute_density_sites

    pdb = tmp_path / "site.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O   WAT A  10       1.000   1.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    original = universe.trajectory.filename
    result = compute_density_sites(
        universe,
        ["WAT"],
        alignment_selection="protein and name CA",
        scratch_dir=str(tmp_path),
        site_density_threshold=0.0,
    )
    assert universe.trajectory.filename == original
    assert result.metadata["aligned_trajectory"].startswith(str(tmp_path))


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
        run_parallel([(_sleep_worker, ()), (_fail_worker, ())], n_jobs=2, stage="Test")
    assert time.monotonic() - started < 12


def test_parallel_dead_worker_stops_the_parent():
    import time

    from kinship.contacts.fast.parallel import run_parallel

    started = time.monotonic()
    with pytest.raises(Exception) as caught:
        run_parallel([(_sleep_worker, ()), (_exit_worker, ())], n_jobs=2, stage="Test")
    assert time.monotonic() - started < 12
    message = str(caught.value).lower()
    assert "worker" in message or "terminated" in message or "died" in message


def test_parallel_returns_results_in_order():
    from kinship.contacts.fast.parallel import run_parallel

    assert run_parallel([(_return_value, (1,)), (_return_value, (2,))], n_jobs=2, stage="Test") == [1, 2]
    assert run_parallel([(_return_value, ("only",))], n_jobs=4, stage="Test") == ["only"]


def _universe_identity(topology):
    import os

    from kinship.contacts.fast.parallel import worker_universe

    return os.getpid(), id(worker_universe(topology))


def test_parallel_workers_open_the_universe_once(tmp_path):
    from kinship.contacts.fast.parallel import _open_universe, run_parallel, worker_universe

    pdb = tmp_path / "one.pdb"
    atom = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
    pdb.write_text(atom + "END\n")
    identities = run_parallel([(_universe_identity, (str(pdb),))] * 8, n_jobs=2, stage="Test")
    pids = {pid for pid, _ in identities}
    assert len(set(identities)) == len(pids) <= 2

    run_parallel([(_universe_identity, (str(pdb),))], n_jobs=1, stage="Test")
    assert _open_universe.cache_info().currsize == 0

    first = worker_universe(str(pdb))
    pdb.write_text(atom + atom.replace("    1  CA", "    2  CB") + "END\n")
    assert len(worker_universe(str(pdb)).atoms) == 2 != len(first.atoms)
    _open_universe.cache_clear()


def test_parallel_prints_worker_status(capsys, tmp_path):
    from kinship.contacts.fast.parallel import run_parallel

    run_parallel(
        [(_return_value, (1,)), (_return_value, (2,))],
        n_jobs=2,
        stage="Scoring contacts",
        status_dir=str(tmp_path),
    )
    message = capsys.readouterr().out
    assert "Scoring contacts: 2 tasks on 2 parallelized workers" in message
    assert f"Writing intermediate files to {tmp_path}" in message
    assert "SystemExit" not in message


def test_active_region_limits_waters_and_water_guard(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.active_region import active_region_selections

    pdb = tmp_path / "site.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   2       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  O   WAT A  10       1.000   1.000   0.000  1.00  0.00           O\n"
        "ATOM      4  O   WAT A  11      40.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    water_sel, hbond_sel = active_region_selections(
        universe, "resid 1", 8.0, use_com=False, water_names=["WAT"]
    )
    assert set(universe.select_atoms(water_sel).resids) == {10}
    # The region limits waters only: every protein residue stays in.
    assert set(universe.select_atoms(hbond_sel).resids) == {1, 2, 10}

    from kinship.core.constants import MAX_WATER_MOLECULES
    from kinship.water.limits import abort_if_too_many_waters, water_molecule_count

    # An 8 Å sphere is well under the cap; a solvent box is not.
    abort_if_too_many_waters(water_molecule_count(universe.select_atoms(water_sel)))
    abort_if_too_many_waters(500)
    try:
        abort_if_too_many_waters(MAX_WATER_MOLECULES + 1)
    except RuntimeError as exc:
        assert "kinship/core/constants.py" in str(exc)
    else:
        raise AssertionError("expected the water-count guard to stop")


def test_clustered_density_uses_active_region_waters(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.active_region import active_region_selections
    from kinship.water.density import compute_density_sites

    pdb = tmp_path / "site.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O   WAT A  10       1.000   1.000   0.000  1.00  0.00           O\n"
        "ATOM      3  O   WAT A  11      40.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    water_sel, _ = active_region_selections(
        universe, "resid 1", 8.0, use_com=False, water_names=["WAT"]
    )
    result = compute_density_sites(
        universe,
        ["WAT"],
        water_selection=f"({water_sel}) and name O*",
        alignment_selection="protein and name CA",
        site_density_threshold=0.0,
        scratch_dir=str(tmp_path),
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
    from kinship.water.density import compute_density_sites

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
    water_sel, _ = active_region_selections(
        universe, "resname ATP", 8.0, use_com=False, water_names=["WAT"]
    )
    import warnings

    with pytest.warns(UserWarning, match="TIP3P"):
        result = compute_density_sites(
            universe,
            ["WAT"],
            water_selection=f"({water_sel}) and name O*",
            alignment_selection="protein and name CA",
            site_output=str(tmp_path / "water_density"),
            site_id_offset=1000,
            scratch_dir=str(tmp_path),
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
    from kinship.water.density import compute_density_sites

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
    water_sel, _ = active_region_selections(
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
            site_density_threshold=0.4,
            water_model="TIP4P",
            retain_observations=False,
            scratch_dir=str(tmp_path),
        )
    assert result.metadata["water_model"] == "TIP4P"
    assert not any("assuming TIP3P" in str(item.message) for item in caught)
    centers = np.asarray(list(result.centers.values()))
    assert len(centers) == 2
    assert ((np.abs(centers[:, 0] - 3.0) < 1.5).any())
    assert ((np.abs(centers[:, 0] - 33.0) < 1.5).any())
    assert result.metadata["max_count"] >= 0.4


def _record_frames(path, frames, contacts):
    from kinship.contacts.fast.hits import KIND_CONTACT, FrameHits, HitRecorder

    recorder = HitRecorder(str(path))
    for frame in frames:
        hits = FrameHits()
        for pair, score in contacts(frame).items():
            hits.add(KIND_CONTACT, pair, score, 3.0)
        recorder.record(frame, hits)
    recorder.close()
    return recorder


def test_contact_passing_late_keeps_frames_from_earlier_workers(tmp_path):
    from kinship.contacts.fast.hits import KIND_CONTACT, load_kept_scores, merge_traces

    # (1, 2) is weak on the first worker's frames and strong on the second's.
    early = _record_frames(tmp_path / "a.bin", range(0, 5), lambda f: {(1, 2): 0.05, (3, 4): 0.01})
    late = _record_frames(tmp_path / "b.bin", range(5, 10), lambda f: {(1, 2): 1.0, (3, 4): 0.01})
    traces = merge_traces([early.traces, late.traces])
    load_kept_scores([early.path, late.path], traces, 10)

    kept = traces[KIND_CONTACT][(1, 2)]
    np.testing.assert_allclose(kept.densify(10), [0.05] * 5 + [1.0] * 5)
    assert kept.minimum_distance() == pytest.approx(3.0)
    assert traces[KIND_CONTACT][(3, 4)].scores is None


def test_min_mean_score_sets_which_contacts_are_reloaded(tmp_path):
    from kinship.contacts.fast.hits import KIND_CONTACT, load_kept_scores, merge_traces

    recorder = _record_frames(tmp_path / "a.bin", range(10), lambda f: {(3, 4): 1.0} if f == 0 else {})
    traces = merge_traces([recorder.traces])
    load_kept_scores([recorder.path], traces, 10)
    assert traces[KIND_CONTACT][(3, 4)].scores is not None  # mean 0.1 passes the default

    traces = merge_traces([recorder.traces])
    load_kept_scores([recorder.path], traces, 10, min_mean_score=0.2)
    assert traces[KIND_CONTACT][(3, 4)].scores is None

    traces = merge_traces([recorder.traces])
    load_kept_scores([recorder.path], traces, 20, min_mean_score=0.0)
    np.testing.assert_allclose(traces[KIND_CONTACT][(3, 4)].densify(20), [1.0] + [0.0] * 19)

    # A pair near enough to be a candidate but never scored is not kept, even at 0.0.
    never = _record_frames(tmp_path / "b.bin", range(4), lambda f: {(5, 6): 0.0})
    traces = merge_traces([never.traces])
    load_kept_scores([never.path], traces, 4, min_mean_score=0.0)
    assert traces[KIND_CONTACT][(5, 6)].scores is None


def test_min_mean_score_is_validated_and_unused_in_detailed():
    from kinship.contacts.options import AnalysisOptions

    with pytest.raises(ValueError, match="min_mean_score"):
        AnalysisOptions(min_mean_score=1.5)
    with pytest.warns(UserWarning, match="min_mean_score has no effect in detailed"):
        AnalysisOptions(fast=False, min_mean_score=0.0).warn_unused("detailed")


def test_site_seen_twice_in_a_frame_keeps_its_best_hit():
    from kinship.contacts.fast.hits import KIND_CLUSTERED, FrameHits

    hits = FrameHits()
    hits.add(KIND_CLUSTERED, (5, 1000), 0.4, 3.5, (1, 0))
    hits.add(KIND_CLUSTERED, (5, 1000), 0.9, 2.8, (2, 0))
    hits.add(KIND_CLUSTERED, (5, 1000), 0.2, 1.0)
    hits.add(KIND_CLUSTERED, (5, 1000), 0.0, 1.0, (4, 4))
    # Parts come from every hit with a score.
    assert hits.by_kind[KIND_CLUSTERED][(5, 1000)] == [0.9, 2.8, (3, 0)]


def test_active_region_limits_waters_but_not_the_solute(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.active_region import (
        active_region_selections,
        solute_heavy_selection,
    )
    from kinship.contacts.selections import LigandSpec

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
    ligand = LigandSpec.parse(["atp"]).clause
    water_sel, hbond_sel = active_region_selections(
        universe, "resname atp", 8.0, use_com=False, water_names=["WAT"],
        ligand_selection=ligand,
    )
    # ALA 2 is 29 Å from the ligand but is still analyzed; only waters are limited.
    heavy = universe.select_atoms(solute_heavy_selection(1, 2, ligand))
    assert set(heavy.resids) == {1, 2, 59}
    assert set(universe.select_atoms(water_sel).resids) == {10}
    assert set(universe.select_atoms(hbond_sel).resids) == {1, 2, 10, 59}

    # Not named as a ligand: the reference still sets the region, but its own
    # contacts are left out, with a warning.
    with pytest.warns(UserWarning, match="not protein, nucleic acid, or a named ligand"):
        active_region_selections(
            universe, "resname atp", 8.0, use_com=False, water_names=["WAT"]
        )
    heavy = universe.select_atoms(solute_heavy_selection(1, 2))
    assert set(heavy.resids) == {1, 2}


def test_clustered_ligand_contact_is_a_water_site(tmp_path):
    from MDAnalysis import Universe

    from kinship.contacts.fast.result_builder import build_fast_result
    from kinship.contacts.fast.hits import PairTrace

    pdb = tmp_path / "ligand.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  atp A  59       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    site = PairTrace(1.0, 2.4, np.array([1.0], dtype=np.float32))
    water = PairTrace(1.0, 2.4, np.array([1.0], dtype=np.float32))

    class _Scorer:
        name = "sigmoid"

    class _Analyzer:
        scorer = _Scorer()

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
    (site_contact,) = result.interactions
    assert list(result.scores.columns) == [site_contact.key.to_token()]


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


def _clustered_result(water_contacts_only=False, water_mode="clustered"):
    """ALA 1 and GLY 5 are in the analyzed region; PHE 10 and PHE 20 are not."""
    import io

    from MDAnalysis import Universe

    from kinship.contacts.fast.hits import PairTrace
    from kinship.contacts.fast.result_builder import build_fast_result

    lines = [
        ("CA", "ALA", 1, 0.0), ("CA", "GLY", 5, 4.0), ("CA", "PHE", 10, 30.0), ("CA", "PHE", 20, 34.0),
    ]
    universe = Universe(io.StringIO("".join(
        f"ATOM  {index:>5}  {name:<3} {resname} A{resid:>4}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
        for index, (name, resname, resid, x) in enumerate(lines, start=1)
    ) + "END\n"), format="PDB")

    class _Analyzer:
        class scorer:
            name = "binary"

    def trace():
        return PairTrace(2.0, 3.8, np.array([1.0, 1.0], dtype=np.float32))

    return build_fast_result(
        analyzer=_Analyzer(), universe=universe, source_file="x.pdb", first_res=1, last_res=20,
        n_frames=2, stride=1, trajectory_length=2, include_waters=True, water_mode=water_mode,
        residue_names={1: "ALA", 5: "GLY", 10: "PHE", 20: "PHE"},
        protein_resids=np.array([1, 5]), hbond_map={},
        all_contact_scores={(1, 5): trace()},
        clustered_contact_scores={(1, 1000): trace()},
        clustered_pair_to_water_resids={(1, 1000): {900}},
        clustered_hbond_pairs=set(), cluster_centers_dict={1000: (1.0, 1.0, 1.0)},
        pipi_detections={(10, 20): trace()}, catpi_detections={},
        water_contacts_only=water_contacts_only,
    )


def _pairs(result):
    return {
        (interaction.endpoint1.number, interaction.endpoint2.number, interaction.interaction_type.to_string())
        for interaction in result.interactions
    }


def test_clustered_mode_keeps_solute_contacts_in_the_region():
    """Clustered mode used to keep only water-site contacts and out-of-region π pairs."""
    assert _pairs(_clustered_result()) == {(1, 5, "vdw"), (1, 1000, "vdw")}


def test_water_contacts_only_drops_solute_contacts_in_fast_modes():
    assert _pairs(_clustered_result(water_contacts_only=True)) == {(1, 1000, "vdw")}


def test_density_sites_read_only_the_strided_frames(tmp_path):
    """A water present only on frames that stride skips is not a site."""
    from MDAnalysis import Universe

    from kinship.water.density import compute_density_sites

    pdb = tmp_path / "stride.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O   WAT A  10       3.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    coordinates = np.zeros((4, 2, 3))
    coordinates[0::2, 1, 0] = 3.0   # scored frames 0 and 2
    coordinates[1::2, 1, 1] = 6.0   # skipped frames 1 and 3
    universe = _universe_with_dcd(pdb, coordinates)
    with pytest.warns(UserWarning, match="TIP3P"):
        result = compute_density_sites(
            universe,
            ["WAT"],
            alignment_selection="protein and name CA",
            scratch_dir=str(tmp_path),
            step=2,
        )
    centers = np.vstack(list(result.centers.values()))
    assert np.min(np.linalg.norm(centers - [3.0, 0.0, 0.0], axis=1)) < 0.5
    assert np.min(np.linalg.norm(centers - [0.0, 6.0, 0.0], axis=1)) > 2.0
    assert len(Universe(str(pdb), result.metadata["aligned_trajectory"]).trajectory) == 2


def _charged_mini_system(tmp_path, n_frames=2):
    """ALA 1 and ALA 5 in contact through ALA 5's backbone N, one water between them, with charges.

    Their CB carbons are 8 Å apart, so the contact is not hydrophobic.
    """
    from MDAnalysis import Universe, Writer

    pdb = tmp_path / "mini.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00  0.00           C\n"
        "ATOM      4  O   ALA A   1       1.500   2.400   0.000  1.00  0.00           O\n"
        "ATOM      5  CB  ALA A   1       2.000  -0.800   1.200  1.00  0.00           C\n"
        "ATOM      6  N   ALA A   5       5.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      7  CA  ALA A   5       9.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      8  C   ALA A   5      10.000   1.400   0.000  1.00  0.00           C\n"
        "ATOM      9  O   ALA A   5       9.500   2.400   0.000  1.00  0.00           O\n"
        "ATOM     10  CB  ALA A   5      10.000  -0.800   1.200  1.00  0.00           C\n"
        "HETATM   11  O   HOH A  10       4.000   0.500   0.000  1.00  0.00           O\n"
        "ATOM     12  H   ALA A   1       0.000   0.000  20.000  1.00  0.00           H\n"
        "END\n"
    )
    universe = Universe(str(pdb))
    dcd = tmp_path / "mini.dcd"
    with Writer(str(dcd), n_atoms=universe.atoms.n_atoms) as writer:
        for _ in range(n_frames):
            writer.write(universe.atoms)
    loaded = Universe(str(pdb), str(dcd))
    loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
    return loaded, str(pdb), str(dcd)


@pytest.mark.parametrize("water_mode", ["individual", "clustered"])
def test_empty_water_region_keeps_solute_contacts(tmp_path, water_mode):
    from kinship.contacts.contact_analyzer import ContactAnalyzer

    universe, pdb, dcd = _charged_mini_system(tmp_path)
    result = ContactAnalyzer(scoring="binary")._analyze_universe(
        universe,
        pdb,
        trajectory=dcd,
        fast=True,
        n_jobs=1,
        include_waters=True,
        water_mode=water_mode,
        active_region="resid 5",
        active_region_radius=1.0,  # no water this close
        site_output=None,
        scratch_dir=str(tmp_path),
    )
    assert [interaction.to_string() for interaction in result.interactions] == [
        "ALA1 ALA5 vdw wc-mc"
    ]
    assert len(result.scores) == 2


@pytest.mark.parametrize("fast", [True, False])
def test_clustered_stride_scores_the_strided_frames(tmp_path, fast):
    from kinship.contacts.contact_analyzer import ContactAnalyzer

    universe, pdb, dcd = _charged_mini_system(tmp_path, n_frames=5)
    result = ContactAnalyzer(scoring="binary")._analyze_universe(
        universe,
        pdb,
        trajectory=dcd,
        fast=fast,
        n_jobs=1,
        stride=2,
        include_waters=True,
        water_mode="clustered",
        site_output=None,
        scratch_dir=str(tmp_path / "not_yet_made"),
    )
    assert len(result.scores) == 3  # frames 0, 2, 4
    assert result.metadata["n_frames"] == 5
    assert any(endpoint.name == "WCL" for interaction in result.interactions
               for endpoint in (interaction.endpoint1, interaction.endpoint2))
