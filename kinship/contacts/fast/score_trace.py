"""Compact per-contact scores that do not allocate a value for every frame."""

from __future__ import annotations

import math
import os
from array import array

import numpy as np

from kinship.contacts.constants import MIN_MEAN_CONTACT_SCORE

HIT_DTYPE = np.dtype([
    ("kind", np.uint8),
    ("res1", np.int32),
    ("res2", np.int32),
    ("frame", np.int32),
    ("score", np.float32),
])
KIND_CONTACT = 0
KIND_PIPI = 1
KIND_CATPI = 2
KIND_CLUSTERED = 3


class ScoreTrace:
    """Nonzero scores plus a running total and minimum distance.

    A contact that appears on one frame stays a few bytes. A dense trajectory
    array is built only for contacts that are kept.
    """

    __slots__ = ("total", "minimum", "frames", "values", "dirty")

    def __init__(self) -> None:
        self.total = 0.0
        self.minimum = math.inf
        self.frames = array("I")
        self.values = array("f")
        self.dirty = False

    def add(self, frame_index: int, score: float, minimum: float | None = None) -> None:
        score = float(score)
        frame_index = int(frame_index)
        if self.frames and self.frames[-1] == frame_index:
            previous = float(self.values[-1])
            if score > previous:
                self.total += score - previous
                self.values[-1] = score
                if minimum is not None:
                    self.minimum = min(self.minimum, float(minimum))
            return
        self.total += score
        if minimum is not None:
            self.minimum = min(self.minimum, float(minimum))
        if score:
            self.frames.append(frame_index)
            self.values.append(score)
        self.dirty = True

    def drain(self):
        """Hand off this frame's hits and forget them."""
        frames, values = self.frames, self.values
        self.frames = array("I")
        self.values = array("f")
        self.dirty = False
        return frames, values

    def mean(self, n_frames: int) -> float:
        if n_frames <= 0:
            return 0.0
        return self.total / int(n_frames)

    def minimum_distance(self) -> float:
        if self.minimum is math.inf:
            return 0.0
        return float(self.minimum)

    def densify(self, n_frames: int) -> np.ndarray:
        values = np.zeros(int(n_frames), dtype=np.float32)
        if self.frames:
            values[np.asarray(self.frames, dtype=np.int64)] = np.asarray(self.values, dtype=np.float32)
        return values

    def merge(self, other: "ScoreTrace", offset: int) -> None:
        self.total += other.total
        if other.minimum < self.minimum:
            self.minimum = other.minimum
        shift = int(offset)
        self.frames.extend(frame + shift for frame in other.frames)
        self.values.extend(other.values)


class HitLog:
    """Append-only file of per-frame contact hits."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._handle = open(path, "wb")
        self._buffer = []
        self.n_records = 0

    def write(self, kind: int, res1: int, res2: int, frame: int, score: float) -> None:
        self._buffer.append((int(kind), int(res1), int(res2), int(frame), float(score)))
        if len(self._buffer) >= 20_000:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        np.asarray(self._buffer, dtype=HIT_DTYPE).tofile(self._handle)
        self.n_records += len(self._buffer)
        self._buffer.clear()

    def close(self) -> None:
        self.flush()
        self._handle.close()


def reload_kept_hits(path: str, traces: dict, kind: int, offset: int, n_frames: int) -> None:
    """Copy spilled hits back into traces that pass the score cutoff."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    kept = {
        pair for pair, trace in traces.items()
        if trace.mean(n_frames) >= MIN_MEAN_CONTACT_SCORE
    }
    if not kept:
        return
    data = np.memmap(path, dtype=HIT_DTYPE, mode="r")
    try:
        shift = int(offset)
        for start in range(0, len(data), 200_000):
            block = np.asarray(data[start:start + 200_000])
            block = block[block["kind"] == kind]
            for record in block:
                pair = (int(record["res1"]), int(record["res2"]))
                trace = traces.get(pair)
                if trace is None or pair not in kept:
                    continue
                trace.frames.append(int(record["frame"]) + shift)
                trace.values.append(float(record["score"]))
    finally:
        del data
