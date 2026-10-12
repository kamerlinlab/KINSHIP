"""Record baseline outputs for every mode in ``modes.py``.

Run once on the reference code:

    python tests/baseline/record_baseline.py [mode ...]
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modes import BASELINE_DIR, BASELINE_FOR, MODES, run_mode, summarize  # noqa: E402


def main(names) -> None:
    with tempfile.TemporaryDirectory(dir=BASELINE_DIR) as workdir:
        for name in names:
            if name in BASELINE_FOR:
                continue
            result = run_mode(name, Path(workdir))
            summary = summarize(result)
            np.savez_compressed(BASELINE_DIR / f"{name}.npz", **summary)
            print(f"{name}: {len(summary['keys'])} interactions, scores {summary['scores'].shape}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODES))
