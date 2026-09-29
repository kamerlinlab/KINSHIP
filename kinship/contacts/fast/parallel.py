"""Process pool that stops when a worker fails."""

from __future__ import annotations

import os
from concurrent.futures import FIRST_COMPLETED, wait
from typing import Callable, Sequence


def run_parallel(tasks: Sequence[tuple[Callable, tuple]], n_jobs: int):
    """Run ``(function, args)`` tasks and return results in submission order.

    A sequential call is used for one task or ``n_jobs == 1``. Otherwise the
    first worker exception, or a worker that exits without returning, stops
    the pool and is reported in the parent. The pool is not joined
    indefinitely: a dead worker used to leave the process blocked on a
    semaphore that had already been removed.
    """
    if n_jobs == 1 or len(tasks) <= 1:
        return [function(*args) for function, args in tasks]

    from joblib.externals.loky.process_executor import ProcessPoolExecutor

    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    workers = max(1, min(int(workers), len(tasks)))
    executor = ProcessPoolExecutor(max_workers=workers)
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
                _stop_executor(executor)
                raise RuntimeError(f"A worker process died (exit code {codes}).")
        return [results[future] for future in futures]
    except BaseException:
        failed = True
        _stop_executor(executor)
        raise
    finally:
        if not failed:
            _finish_executor(executor)
        reap_worker_processes()


def _dead_workers(executor) -> list:
    """Workers that exited with an error while tasks were still pending."""
    processes = getattr(executor, "_processes", None) or {}
    dead = []
    for process in list(processes.values()):
        # is_alive() refreshes exitcode, which stays None until the process is polled.
        process.is_alive()
        if process.exitcode not in (None, 0):
            dead.append(process)
    return dead


def _finish_executor(executor) -> None:
    """Shut the pool down, and do not block interpreter exit if it will not join."""
    try:
        executor.shutdown(wait=False, kill_workers=False)
    except TypeError:
        executor.shutdown(wait=False)
    manager = getattr(executor, "_executor_manager_thread", None)
    if manager is None:
        return
    manager.join(timeout=2.0)
    if manager.is_alive():
        manager.daemon = True


def _stop_executor(executor) -> None:
    """Kill remaining workers without waiting on a broken pool."""
    if getattr(executor, "_executor_manager_thread", None) is None and getattr(
        executor, "_processes", None
    ) in (None, {}):
        return
    try:
        executor.shutdown(wait=False, kill_workers=True)
    except TypeError:
        executor.shutdown(wait=False)
    manager = getattr(executor, "_executor_manager_thread", None)
    if manager is None:
        return
    manager.join(timeout=1.0)
    if manager.is_alive():
        # A non-daemon manager thread blocks interpreter shutdown after the
        # worker that owned its semaphore is already gone.
        manager.daemon = True


def reap_worker_processes() -> None:
    """Terminate child processes still alive after a pool should be gone.

    A multiprocessing hydrogen-bond pool, or a loky worker killed by the OS,
    otherwise keeps the interpreter from exiting.
    """
    import multiprocessing

    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    for child in children:
        child.join(timeout=1.0)


def _parallel_value(value):
    return value


def _parallel_fail():
    raise RuntimeError("worker failed")


def _parallel_sleep():
    import time

    time.sleep(30)
    return "slow"


def _parallel_die():
    os._exit(1)
