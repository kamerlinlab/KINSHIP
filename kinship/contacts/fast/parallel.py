"""Process pool that stops when a worker fails."""

from __future__ import annotations

import os
import signal
from concurrent.futures import FIRST_COMPLETED, wait
from typing import Callable, Optional, Sequence


def _exit_on_sigterm(signum, frame):
    """Leave a stopped worker without printing ``SystemExit``."""
    os._exit(0)


def _worker_init() -> None:
    """Stop SIGTERM from raising ``SystemExit``.

    Importing ``gsd`` installs a handler that calls ``sys.exit(1)``. The
    worker runtime prints that as a traceback when the pool halts a process
    that has already finished its task.
    """
    if getattr(signal, "_kinship_quiet_sigterm", False):
        return
    install = signal.signal

    def _redirect(sig, handler):
        if sig == signal.SIGTERM:
            return install(sig, _exit_on_sigterm)
        return install(sig, handler)

    signal.signal = _redirect
    signal._kinship_quiet_sigterm = True
    install(signal.SIGTERM, _exit_on_sigterm)


def run_parallel(
    tasks: Sequence[tuple[Callable, tuple]],
    n_jobs: int,
    *,
    status_dir: Optional[str] = None,
):
    """Run ``(function, args)`` tasks and return results in submission order.

    One task, or ``n_jobs == 1``, runs in this process. Otherwise the first
    worker exception or a worker that exits without returning stops the pool
    and is raised here. Shutdown does not wait forever on a worker that is
    already gone.
    """
    if n_jobs == 1 or len(tasks) <= 1:
        return [function(*args) for function, args in tasks]

    from joblib.externals.loky.process_executor import ProcessPoolExecutor

    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    workers = max(1, min(int(workers), len(tasks)))
    print(f"Initiating {workers} parallelized workers")
    if status_dir:
        print(f"Writing intermediate files to {status_dir}")
    executor = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init)
    failed = False
    try:
        futures = [executor.submit(function, *args) for function, args in tasks]
        pending = set(futures)
        results = {}
        while pending:
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                results[future] = future.result()
            if done:
                continue
            dead = _dead_workers(executor)
            if dead:
                failed = True
                codes = ", ".join(str(process.exitcode) for process in dead)
                _shutdown(executor, kill=True)
                raise RuntimeError(f"A worker process died (exit code {codes}).")
        return [results[future] for future in futures]
    except BaseException:
        failed = True
        _shutdown(executor, kill=True)
        raise
    finally:
        print("Halting parallelized workers")
        if not failed:
            _shutdown(executor, kill=False)
        reap_worker_processes()


def _dead_workers(executor) -> list:
    """Workers that exited with an error while tasks were still pending."""
    processes = getattr(executor, "_processes", None) or {}
    dead = []
    for process in list(processes.values()):
        process.is_alive()  # refreshes exitcode
        if process.exitcode not in (None, 0):
            dead.append(process)
    return dead


def _shutdown(executor, *, kill: bool) -> None:
    """Close the pool. A live manager thread is made daemonic so exit is not blocked."""
    manager = getattr(executor, "_executor_manager_thread", None)
    processes = getattr(executor, "_processes", None)
    if kill and manager is None and processes in (None, {}):
        return
    try:
        executor.shutdown(wait=False, kill_workers=kill)
    except TypeError:
        executor.shutdown(wait=False)
    manager = getattr(executor, "_executor_manager_thread", None)
    if manager is None:
        return
    manager.join(timeout=1.0 if kill else 2.0)
    if manager.is_alive():
        manager.daemon = True


def reap_worker_processes() -> None:
    """Terminate child processes still alive after the pool has shut down."""
    import multiprocessing

    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    for child in children:
        child.join(timeout=1.0)
