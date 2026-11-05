"""Analysis modes recorded as baseline outputs.

Each mode is run by ``record_baseline.py`` on the code being replaced and by
``tests/test_baseline_equivalence.py`` on the current code. Both must agree.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

BASELINE_DIR = Path(__file__).resolve().parent
TESTS_DIR = BASELINE_DIR.parent
REGION = "resid 100"
REGION_RADIUS = 10.0

# name -> (scoring, structure, analyze keyword arguments, needs multiprocessing)
MODES = {
    "fast_protein_sigmoid": ("sigmoid", "adk", {}, False),
    "fast_protein_binary": ("binary", "adk", {}, False),
    "fast_individual_region": (
        "sigmoid",
        "adk",
        {
            "include_waters": True,
            "water_mode": "individual",
            "active_region": REGION,
            "active_region_radius": REGION_RADIUS,
        },
        False,
    ),
    "fast_clustered_region": (
        "sigmoid",
        "adk",
        {
            "include_waters": True,
            "water_mode": "clustered",
            "active_region": REGION,
            "active_region_radius": REGION_RADIUS,
            "site_output": None,
        },
        False,
    ),
    # Recorded after the water shell changed from a sphere around the protein
    # center to every water near a protein atom. 3.5 Å keeps the file small.
    "fast_individual_shell": (
        "sigmoid",
        "adk",
        {"include_waters": True, "water_mode": "individual", "water_shell_radius": 3.5},
        False,
    ),
    "fast_protein_sigmoid_parallel": ("sigmoid", "adk", {"n_jobs": 2}, True),
    "fast_clustered_region_parallel": (
        "sigmoid",
        "adk",
        {
            "include_waters": True,
            "water_mode": "clustered",
            "active_region": REGION,
            "active_region_radius": REGION_RADIUS,
            "site_output": None,
            "n_jobs": 2,
        },
        True,
    ),
    "detailed_protein": ("binary", "adk", {"fast": False, "stride": 5}, False),
    # Re-recorded with the new water shell, like fast_individual_shell. 3.5 Å
    # keeps the detailed H-bond search short.
    "detailed_waters": (
        "binary",
        "adk",
        {"fast": False, "stride": 5, "include_waters": True, "water_shell_radius": 3.5},
        False,
    ),
    "detailed_protein_parallel": (
        "binary",
        "adk",
        {"fast": False, "stride": 5, "n_jobs": 2},
        True,
    ),
    # GTP was analyzed by default when this was recorded; it must now be named.
    "single_frame": ("binary", "pdb", {"ligands": ["GTP"]}, False),
}

# A parallel run must reproduce the single-process run. The parallel fast path
# in the reference code dropped early-chunk frames, so it was not recorded.
BASELINE_FOR = {
    "fast_protein_sigmoid_parallel": "fast_protein_sigmoid",
    "fast_clustered_region_parallel": "fast_clustered_region",
    "detailed_protein_parallel": "detailed_protein",
}

# Keyword names used when the baseline was recorded -> current names.
RENAMED_KEYWORDS: dict[str, str] = {
    "active_region_reference": "active_region",
    "water_density_output": "site_output",
    "water_density_threshold": "site_density_threshold",
    "water_density_delta": "site_grid_spacing",
    "solvate_radius": "water_shell_radius",
}


def structure_files(structure: str, workdir: Path) -> tuple[str, str | None]:
    """Copy inputs into ``workdir`` so prepped files and offsets stay out of the tree."""
    workdir.mkdir(parents=True, exist_ok=True)
    if structure == "adk":
        from MDAnalysisTests.datafiles import TPR, XTC

        topology = workdir / Path(TPR).name
        trajectory = workdir / "adk_whole.xtc"
        if not topology.exists():
            shutil.copy(TPR, topology)
        if not trajectory.exists():
            _write_whole_trajectory(TPR, XTC, trajectory)
        return str(topology), str(trajectory)
    source = TESTS_DIR / "1XTS_with_H.pdb"
    target = workdir / source.name
    if not target.exists():
        shutil.copy(source, target)
    return str(target), None


def _write_whole_trajectory(topology, trajectory, target: Path) -> None:
    """The adk test trajectory splits molecules across the box; analysis needs them whole."""
    from MDAnalysis import Universe, Writer
    from MDAnalysis.transformations import unwrap

    universe = Universe(topology, trajectory)
    universe.trajectory.add_transformations(unwrap(universe.atoms))
    with Writer(str(target), universe.atoms.n_atoms) as writer:
        for _ in universe.trajectory:
            writer.write(universe.atoms)


def run_mode(name: str, workdir: Path):
    """Run one mode with the current keyword names, from inside ``workdir``."""
    from kinship.contacts import ContactAnalyzer

    scoring, structure, options, _parallel = MODES[name]
    workdir = Path(workdir).resolve()
    topology, trajectory = structure_files(structure, workdir)
    options = {RENAMED_KEYWORDS.get(key, key): value for key, value in options.items()}
    analyzer = ContactAnalyzer(scoring=scoring)
    previous = os.getcwd()
    os.chdir(workdir)
    try:
        if trajectory is None:
            return analyzer.analyze(topology, **options)
        return analyzer.analyze(topology, trajectory, **options)
    finally:
        os.chdir(previous)


def summarize(result) -> dict:
    """Arrays that identify a result independent of interaction order."""
    keys = [interaction.key.to_token() for interaction in result.interactions]
    distances = np.asarray([interaction.distance for interaction in result.interactions], dtype=float)
    if result.scores is None:
        scores = np.zeros((1, len(keys)), dtype=float)
    else:
        scores = np.asarray(result.scores.to_numpy(dtype=float), dtype=float)
        if scores.ndim == 1:
            scores = scores.reshape(-1, len(keys))
    order = np.argsort(np.asarray(keys, dtype=object))
    return {
        "keys": np.asarray(keys, dtype=str)[order],
        "distances": distances[order],
        "scores": scores[:, order] if scores.size else scores,
    }
