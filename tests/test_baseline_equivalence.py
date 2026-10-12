"""The current code must reproduce the recorded baseline for every analysis mode."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "baseline"))

from modes import BASELINE_DIR, BASELINE_FOR, MODES, run_mode, summarize  # noqa: E402

pytest.importorskip("MDAnalysisTests")


@pytest.mark.parametrize("name", sorted(MODES))
def test_matches_baseline(name, tmp_path):
    recorded = BASELINE_DIR / f"{BASELINE_FOR.get(name, name)}.npz"
    if not recorded.exists():
        pytest.skip(f"no baseline recorded for {name}")
    expected = np.load(recorded)
    actual = summarize(run_mode(name, tmp_path))

    missing = sorted(set(expected["keys"]) - set(actual["keys"]))
    extra = sorted(set(actual["keys"]) - set(expected["keys"]))
    assert not missing and not extra, f"missing {missing[:5]} extra {extra[:5]}"
    np.testing.assert_allclose(actual["distances"], expected["distances"], atol=1e-4)
    assert actual["scores"].shape == expected["scores"].shape
    np.testing.assert_allclose(actual["scores"], expected["scores"], atol=1e-4)
