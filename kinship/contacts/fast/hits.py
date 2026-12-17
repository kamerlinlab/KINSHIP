"""Per-contact running totals in memory, per-frame hits on disk.

Workers keep only a total, a closest distance, and the residue parts seen
(as ``pairs.PART_BITS``) for each contact and append
every nonzero hit to a log file, tagged with its position in the analyzed
frames. The parent sums the totals of all workers, decides which contacts
pass ``MIN_MEAN_CONTACT_SCORE``, and reads the logs once to fill in their
per-frame scores. A contact therefore never loses frames because it passed
the cutoff late, and nothing proportional to frames x contacts is held in
memory until the kept contacts are known.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Tuple

import numpy as np

from kinship.core.constants import MIN_MEAN_CONTACT_SCORE

KIND_CONTACT = 0
KIND_PIPI = 1
KIND_CATPI = 2
KIND_CLUSTERED = 3
KIND_METAL = 4
KIND_HALOGEN = 5
KINDS = (KIND_CONTACT, KIND_PIPI, KIND_CATPI, KIND_CLUSTERED, KIND_METAL, KIND_HALOGEN)

HIT_DTYPE = np.dtype([
    ("kind", np.uint8),
    ("res1", np.int32),
    ("res2", np.int32),
    ("frame", np.int32),
    ("score", np.float32),
])
_FLUSH_RECORDS = 20_000
_READ_RECORDS = 1_000_000

Pair = Tuple[int, int]


class PairTrace:
    """Total score, closest distance, and parts of one contact; per-frame scores once kept.

    ``parts`` holds the part bits of each residue of the pair, OR-ed over the
    frames on which the contact scored.
    """

    __slots__ = ("total", "minimum", "scores", "parts")

    def __init__(
        self, total: float = 0.0, minimum: float = math.inf, scores=None, parts=(0, 0)
    ) -> None:
        self.total = total
        self.minimum = minimum
        self.scores = scores
        self.parts = (int(parts[0]), int(parts[1]))

    def add_parts(self, parts) -> None:
        self.parts = (self.parts[0] | int(parts[0]), self.parts[1] | int(parts[1]))

    def mean(self, n_frames: int) -> float:
        return self.total / int(n_frames) if n_frames > 0 else 0.0

    def minimum_distance(self) -> float:
        return 0.0 if self.minimum is math.inf else float(self.minimum)

    def densify(self, n_frames: int) -> np.ndarray:
        if self.scores is None:
            return np.zeros(int(n_frames), dtype=np.float32)
        return self.scores


class FrameHits:
    """One frame's hits per kind.

    A pair seen twice in a frame (several waters on one site) keeps its
    highest score; its distance is the closest among the hits that raised it,
    and its parts are those of every hit with a score.
    """

    def __init__(self) -> None:
        self.by_kind: Dict[int, Dict[Pair, list]] = {kind: {} for kind in KINDS}

    def add(
        self, kind: int, pair: Pair, score: float, minimum: float | None = None, parts=None
    ) -> None:
        hits = self.by_kind[kind]
        score = float(score)
        bits = (int(parts[0]), int(parts[1])) if parts is not None and score else (0, 0)
        previous = hits.get(pair)
        if previous is None:
            hits[pair] = [score, minimum, bits]
            return
        previous[2] = (previous[2][0] | bits[0], previous[2][1] | bits[1])
        if score > previous[0]:
            previous[0] = score
            if minimum is not None:
                previous[1] = minimum if previous[1] is None else min(previous[1], minimum)


class HitRecorder:
    """Running totals per contact plus an append-only hit log for one worker."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.traces: Dict[int, Dict[Pair, PairTrace]] = {kind: {} for kind in KINDS}
        self._handle = open(path, "wb")
        self._buffer: List[tuple] = []

    def record(self, frame_position: int, hits: FrameHits) -> None:
        for kind, frame_hits in hits.by_kind.items():
            traces = self.traces[kind]
            for pair, (score, minimum, parts) in frame_hits.items():
                trace = traces.get(pair)
                if trace is None:
                    trace = traces[pair] = PairTrace()
                trace.total += score
                trace.add_parts(parts)
                if minimum is not None and minimum < trace.minimum:
                    trace.minimum = float(minimum)
                if score:
                    self._buffer.append((kind, pair[0], pair[1], frame_position, score))
        if len(self._buffer) >= _FLUSH_RECORDS:
            self._flush()

    def _flush(self) -> None:
        if self._buffer:
            np.asarray(self._buffer, dtype=HIT_DTYPE).tofile(self._handle)
            self._buffer.clear()

    def close(self) -> None:
        self._flush()
        self._handle.close()


def merge_traces(per_worker: Iterable[Dict[int, Dict[Pair, PairTrace]]]) -> Dict[int, Dict[Pair, PairTrace]]:
    """Sum totals and combine the closest distance and parts of every contact across workers."""
    merged: Dict[int, Dict[Pair, PairTrace]] = {kind: {} for kind in KINDS}
    for traces in per_worker:
        for kind, by_pair in traces.items():
            dest = merged[kind]
            for pair, trace in by_pair.items():
                total = dest.get(pair)
                if total is None:
                    dest[pair] = PairTrace(trace.total, trace.minimum, parts=trace.parts)
                else:
                    total.total += trace.total
                    total.minimum = min(total.minimum, trace.minimum)
                    total.add_parts(trace.parts)
    return merged


def _pair_codes(first, second) -> np.ndarray:
    return (np.asarray(first, dtype=np.int64) << 32) | (np.asarray(second, dtype=np.int64) & 0xFFFFFFFF)


def load_kept_scores(
    log_paths: Iterable[str],
    traces: Dict[int, Dict[Pair, PairTrace]],
    n_frames: int,
) -> None:
    """Give every contact whose mean passes the cutoff its per-frame scores."""
    lookup = {}
    for kind, by_pair in traces.items():
        kept = [pair for pair, trace in by_pair.items() if trace.mean(n_frames) >= MIN_MEAN_CONTACT_SCORE]
        if not kept:
            continue
        codes = _pair_codes([pair[0] for pair in kept], [pair[1] for pair in kept])
        order = np.argsort(codes)
        scores = np.zeros((len(kept), int(n_frames)), dtype=np.float32)
        for row, pair in enumerate(kept):
            by_pair[pair].scores = scores[row]
        lookup[kind] = (codes[order], order, scores)
    if not lookup:
        return

    for path in log_paths:
        if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        log = np.memmap(path, dtype=HIT_DTYPE, mode="r")
        try:
            for start in range(0, len(log), _READ_RECORDS):
                block = np.asarray(log[start:start + _READ_RECORDS])
                for kind, (sorted_codes, order, scores) in lookup.items():
                    hits = block[block["kind"] == kind]
                    codes = _pair_codes(hits["res1"], hits["res2"])
                    index = np.minimum(np.searchsorted(sorted_codes, codes), len(sorted_codes) - 1)
                    found = sorted_codes[index] == codes
                    scores[order[index[found]], hits["frame"][found]] = hits["score"][found]
        finally:
            del log
