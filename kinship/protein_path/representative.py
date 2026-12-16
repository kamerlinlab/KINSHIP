"""Representative paths: a few paths that cover most of a larger path set.

Drawing every near-shortest path is impossible on a protein graph (thousands
per residue pair), so paths are chosen greedily: each next path is the
candidate that adds the most not-yet-covered edge usage. Coverage is the
share of total edge usage on the chosen paths, so it reports how much of the
path set the drawn paths stand for.

For one residue pair (:func:`representative_pair_paths`), the candidates are
"via-edge" paths: for every edge (a, b) with ``d(s, a) + length(a, b) +
d(b, t)`` within ``(1 + within)`` of the shortest length, the shortest
s→a→b→t path. Two Dijkstra runs give all of them, and they span the
alternative routes without enumerating every path.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Hashable, List, Sequence, Tuple

import networkx as nx
import pandas as pd

TIE_TOLERANCE = 1e-9


def edge_key(left: Hashable, right: Hashable) -> frozenset:
    return frozenset((left, right))


def path_edges(path: Sequence[Hashable]) -> set:
    return {edge_key(left, right) for left, right in zip(path, path[1:])}


def pick_by_coverage(
    candidates: Sequence[Sequence[Hashable]],
    usage: Dict[frozenset, float],
    n_paths: int,
    *,
    required: Sequence[Sequence[int]] = (),
) -> List[Tuple[int, float]]:
    """Greedily choose candidates that cover the most edge usage.

    One candidate is taken first from each list of indices in ``required``
    (the one adding the most usage), then the best remaining candidates up to
    ``n_paths`` in total. Selection stops early when no candidate adds usage.
    Returns ``(candidate index, cumulative coverage)`` pairs; ties go to the
    earlier candidate.
    """
    total = sum(usage.values())
    edges = [path_edges(path) for path in candidates]
    covered: set = set()
    chosen: List[Tuple[int, float]] = []

    def gain(index: int) -> float:
        return sum(usage.get(edge, 0.0) for edge in edges[index] - covered)

    def take(index: int) -> None:
        covered.update(edges[index])
        share = sum(usage.get(edge, 0.0) for edge in covered) / total if total > 0 else 1.0
        chosen.append((index, share))

    taken: set = set()
    for group in required:
        options = [index for index in group if index not in taken]
        if options:
            best = max(options, key=lambda index: (gain(index), -index))
            taken.add(best)
            take(best)
    while len(chosen) < n_paths:
        options = [index for index in range(len(candidates)) if index not in taken]
        if not options:
            break
        best = max(options, key=lambda index: (gain(index), -index))
        if gain(best) <= TIE_TOLERANCE:
            break
        taken.add(best)
        take(best)
    return chosen


def representative_pair_paths(
    graph: nx.Graph,
    source: Any,
    target: Any,
    *,
    within: float = 0.1,
    n_paths: int = 5,
    weighted: bool = True,
) -> Tuple[pd.DataFrame, Dict[frozenset, float]]:
    """Up to ``n_paths`` paths from ``source`` to ``target`` covering the near-shortest routes.

    Candidates are the via-edge paths no longer than ``(1 + within)`` times
    the shortest (see the module docstring). The first path drawn is always
    the shortest; the rest each add the most edge usage not yet covered,
    where an edge's usage is the fraction of candidates that use it.

    Returns a frame with one row per path (``path``, ``hops``, ``length``,
    ``length_excess`` over the shortest as a fraction, cumulative ``coverage``) and
    the usage of every candidate edge, keyed by ``frozenset((u, v))``.
    Raises ``networkx.NetworkXNoPath`` when the two nodes are not connected.
    """
    if within < 0:
        raise ValueError("within must be >= 0")
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")
    if source == target:
        raise ValueError("source and target must differ")

    def length(data) -> float:
        return float(data.get("length", 1.0)) if weighted else 1.0

    weight = lambda _left, _right, data: length(data)
    from_source, to_node = nx.single_source_dijkstra(graph, source, weight=weight)
    if target not in from_source:
        raise nx.NetworkXNoPath(f"No path between {source} and {target}")
    from_target, to_target = nx.single_source_dijkstra(graph, target, weight=weight)
    shortest = from_source[target]
    budget = shortest * (1.0 + within) + TIE_TOLERANCE

    found = {tuple(to_node[target]): shortest}
    for left, right, data in graph.edges(data=True):
        step = length(data)
        for near, far in ((left, right), (right, left)):
            if near not in from_source or far not in from_target:
                continue
            total = from_source[near] + step + from_target[far]
            if total > budget:
                continue
            path = tuple(to_node[near] + to_target[far][::-1])
            if len(set(path)) == len(path):
                found.setdefault(path, total)

    candidates = sorted(found, key=lambda path: (found[path], [str(node) for node in path]))
    counts = Counter(edge for path in candidates for edge in path_edges(path))
    usage = {edge: count / len(candidates) for edge, count in counts.items()}
    first = candidates.index(tuple(to_node[target]))
    picked = pick_by_coverage(candidates, usage, n_paths, required=[[first]])
    rows = [
        {
            "path": list(candidates[index]),
            "hops": len(candidates[index]) - 1,
            "length": found[candidates[index]],
            "length_excess": found[candidates[index]] / shortest - 1.0 if shortest > 0 else 0.0,
            "coverage": coverage,
        }
        for index, coverage in picked
    ]
    return pd.DataFrame(rows, columns=["path", "hops", "length", "length_excess", "coverage"]), usage
