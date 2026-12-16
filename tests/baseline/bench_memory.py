"""Peak memory and wall time for each baseline mode, one fresh process per mode.

    python tests/baseline/bench_memory.py [--out results.json] [mode ...]

``peak_mb`` is the parent's peak resident memory. ``worker_peak_mb`` is the
largest peak among its finished child processes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

_CHILD = """
import json, resource, sys, time
from pathlib import Path
sys.path.insert(0, {here!r})
from modes import run_mode
start = time.perf_counter()
result = run_mode({name!r}, Path({workdir!r}))
elapsed = time.perf_counter() - start
from joblib.externals.loky import reusable_executor
if reusable_executor._executor is not None:
    reusable_executor._executor.shutdown(wait=True)
scale = 1 if sys.platform == "darwin" else 1024
own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
print("BENCH " + json.dumps({{
    "seconds": round(elapsed, 2),
    "peak_mb": round(own / 1e6, 1),
    "worker_peak_mb": round(children / 1e6, 1),
    "interactions": len(result.interactions),
}}))
"""


def bench(name: str, workdir: str) -> dict:
    code = _CHILD.format(here=str(HERE), name=name, workdir=workdir)
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    for line in completed.stdout.splitlines():
        if line.startswith("BENCH "):
            return json.loads(line[len("BENCH "):])
    return {"error": (completed.stderr or completed.stdout).strip().splitlines()[-1:]}


def main() -> None:
    sys.path.insert(0, str(HERE))
    from modes import MODES

    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="*")
    parser.add_argument("--out")
    args = parser.parse_args()
    results = {}
    with tempfile.TemporaryDirectory(dir=HERE) as workdir:
        for name in args.modes or list(MODES):
            results[name] = bench(name, workdir)
            print(f"{name:34s} {results[name]}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
