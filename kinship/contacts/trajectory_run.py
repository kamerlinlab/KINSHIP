"""Setup shared by the fast and detailed trajectory paths.

- ``run_directory``: the temporary folder of one analysis.
- ``find_density_sites``: clustered-mode water sites on the aligned, strided frames.
- ``worker_files``: whether frames can be scored in worker processes.
- ``split_frames`` and ``run_frame_blocks``: score blocks of frames in this
  process or in workers, and return the block results in frame order.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from MDAnalysis import Universe
from MDAnalysis.coordinates.memory import MemoryReader

from kinship.contacts.options import AnalysisOptions
from kinship.water.density import compute_density_sites
from kinship.contacts.fast.parallel import run_parallel, worker_universe

logger = logging.getLogger(__name__)


@contextmanager
def run_directory(options: AnalysisOptions):
    """A temporary folder under ``options.scratch_dir`` (default: the working directory).

    It is removed when the analysis succeeds, and kept, with its path
    printed, when the analysis fails.
    """
    parent = options.scratch_dir or os.getcwd()
    os.makedirs(parent, exist_ok=True)
    path = tempfile.mkdtemp(prefix="kinship-", dir=parent)
    try:
        yield path
    except BaseException:
        print(f"Analysis failed; scratch files kept for inspection:\n  {path}")
        raise
    shutil.rmtree(path, ignore_errors=True)


@dataclass
class DensitySites:
    """Water sites of one clustered-mode run.

    ``centers`` maps each site's contact ID (above every residue number) to
    its center. ``aligned_trajectory`` holds only the strided frames, so
    frame ``i`` of it is analyzed frame ``i``.
    """

    centers: Dict[int, np.ndarray]
    aligned_trajectory: Optional[str]
    metadata: dict = field(default_factory=dict)


def find_density_sites(
    universe: Universe,
    options: AnalysisOptions,
    run_dir: str,
    topology: str,
    region_waters: Optional[str] = None,
) -> DensitySites:
    """Density-grid water sites on every ``options.stride``-th frame, aligned on the protein.

    ``region_waters`` limits the waters to an active region.
    """
    logger.info("Computing water density sites...")
    site_offset = int(universe.residues.resids.max()) + 1
    result = compute_density_sites(
        universe,
        options.water_names,
        water_selection=f"({region_waters}) and name O*" if region_waters else None,
        site_density_threshold=options.site_density_threshold,
        site_grid_spacing=options.site_grid_spacing,
        site_output=options.site_output,
        site_cutoff=options.site_cutoff,
        site_id_offset=site_offset,
        water_model=options.water_model,
        retain_observations=False,
        scratch_dir=run_dir,
        topology=topology,
        step=options.stride,
    )
    metadata = dict(result.metadata or {})
    centers = {
        site_offset + index: np.asarray(center, dtype=float)
        for index, center in enumerate(result.centers.values())
    }
    logger.info(
        "Found %s water density sites (max %.3f bulk, threshold %.3f)",
        len(centers),
        float(metadata.get("max_count", 0.0)),
        float(metadata.get("site_density_threshold", options.site_density_threshold)),
    )
    if metadata.get("density_dx"):
        logger.info(
            "Wrote water density grid to %s and hotspots to %s",
            metadata["density_dx"],
            metadata["density_sites"],
        )
    return DensitySites(centers, metadata.get("aligned_trajectory"), metadata)


def worker_files(universe: Universe, topology, trajectory, n_jobs: int, n_frames: int):
    """(topology, trajectory) for worker processes, or None to score in this process.

    Workers reopen the files, so both must be on disk; an in-memory
    trajectory stays here, with a warning when ``n_jobs`` asked for workers.
    """
    if n_jobs == 1 or n_frames < 2:
        return None
    if not topology or not trajectory or isinstance(universe.trajectory, MemoryReader):
        warnings.warn(
            "n_jobs>1 needs on-disk topology/trajectory files; running sequentially.",
            UserWarning,
            stacklevel=3,
        )
        return None
    return topology, trajectory


def split_frames(frames: Sequence[int], n_blocks: int) -> List[List[int]]:
    """``n_blocks`` contiguous blocks of frames, sizes differing by at most one."""
    n_blocks = max(1, min(int(n_blocks), len(frames)))
    return [[int(frame) for frame in block] for block in np.array_split(list(frames), n_blocks) if len(block)]


def run_frame_blocks(
    universe: Universe,
    files,
    blocks: Sequence[Sequence[int]],
    n_jobs: int,
    score_block: Callable,
    *args,
    stage: str,
    status_dir: Optional[str] = None,
) -> list:
    """``score_block(universe, frames, first_position, *args)`` for every block, in frame order.

    ``first_position`` is the index of a block's first frame among all
    analyzed frames. With ``files`` (from ``worker_files``) and more than one
    block, blocks run in worker processes that each open their own Universe;
    otherwise they run here on ``universe``. ``score_block`` and ``args``
    must be picklable. ``stage`` names the work when workers start.
    """
    starts = np.cumsum([0] + [len(block) for block in blocks[:-1]]).tolist()
    if files is None or len(blocks) <= 1:
        return [score_block(universe, block, start, *args) for block, start in zip(blocks, starts)]

    files = _absolute_paths(*files)
    return run_parallel(
        [
            (_score_block_in_worker, (files, score_block, block, start, args))
            for block, start in zip(blocks, starts)
        ],
        n_jobs,
        stage=stage,
        status_dir=status_dir,
    )


def _absolute_paths(topology, trajectory):
    """Workers are reused across analyses and keep the directory they started
    in, so a relative path would be read from there, or not found."""
    if isinstance(trajectory, (list, tuple)):
        trajectory = tuple(os.path.abspath(path) for path in trajectory)
    elif trajectory is not None:
        trajectory = os.path.abspath(trajectory)
    return os.path.abspath(topology), trajectory


def _score_block_in_worker(files, score_block, frames, first_position, args):
    return score_block(worker_universe(*files), frames, first_position, *args)
