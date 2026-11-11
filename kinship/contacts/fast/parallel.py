"""Process pool for trajectory work.

Workers come from loky, joblib's process pool. Unlike the standard library's
spawn pool, it does not need an ``if __name__ == "__main__":`` guard in the
calling script. The pool is reused by consecutive calls (the H-bond pass and
the scoring pass of one analysis) and its workers exit after
``WORKER_IDLE_SECONDS`` without work. Each worker keeps the last Universe it
opened, so the trajectory is opened once per worker, not once per task.
"""

from __future__ import annotations

import os
from concurrent.futures import FIRST_EXCEPTION, wait
from functools import lru_cache
from typing import Callable, Optional, Sequence

WORKER_IDLE_SECONDS = 10


def worker_universe(topology: str, trajectory=None):
    """This process's Universe for ``topology``/``trajectory``, opened once.

    ``trajectory`` is one file or a list of files read back to back. A file
    rewritten under the same name opens a new Universe.
    """
    if isinstance(trajectory, (list, tuple)):
        trajectory = tuple(str(path) for path in trajectory)
    stamps = (_file_stamp(topology), _file_stamp(trajectory))
    return _open_universe(topology, trajectory, stamps)


def _file_stamp(path):
    if not path:
        return None
    if isinstance(path, tuple):
        return tuple(_file_stamp(item) for item in path)
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=1)
def _open_universe(topology: str, trajectory, _stamps):
    from MDAnalysis import Universe

    if isinstance(trajectory, tuple):
        return Universe(topology, list(trajectory))
    return Universe(topology, trajectory) if trajectory else Universe(topology)


def _init_worker() -> None:
    """One BLAS/OpenMP thread per worker, so n_jobs workers use n_jobs cores."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(1)


def worker_count(n_jobs: int, n_tasks: int) -> int:
    """Processes to start: ``n_jobs``, or every CPU when negative, but no more than the tasks."""
    from kinship.contacts.options import cpu_count

    return max(1, min(cpu_count(n_jobs), int(n_tasks)))


def run_parallel(
    tasks: Sequence[tuple[Callable, tuple]],
    n_jobs: int,
    *,
    status_dir: Optional[str] = None,
    verbose: bool = True,
):
    """Run ``(function, args)`` tasks and return results in submission order.

    One task, or ``n_jobs == 1``, runs in this process. Otherwise the first
    task that raises, or a worker that dies, stops every worker and the error
    is raised here.
    """
    if n_jobs == 1 or len(tasks) <= 1:
        try:
            return [function(*args) for function, args in tasks]
        finally:
            _open_universe.cache_clear()

    from joblib.externals.loky import get_reusable_executor

    from kinship.core.progress import progress

    workers = worker_count(n_jobs, len(tasks))
    progress(f"Running {len(tasks)} tasks on {workers} parallelized workers", verbose=verbose)
    if status_dir:
        progress(f"Writing intermediate files to {status_dir}", verbose=verbose)
    executor = get_reusable_executor(
        max_workers=workers, timeout=WORKER_IDLE_SECONDS, initializer=_init_worker
    )
    try:
        futures = [executor.submit(function, *args) for function, args in tasks]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for future in done:
            if future.exception() is not None:
                raise future.exception()
        return [future.result() for future in futures]
    except BaseException:
        progress("Halting parallelized workers", verbose=verbose)
        executor.shutdown(wait=True, kill_workers=True)
        raise
