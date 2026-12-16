"""Distance-weighted source→sink betweenness on a residue graph.

Every residue outside the sink set T (e.g. an active site) is a source,
weighted by its graph distance to T, so distal residues dominate:

    w(s) = d(s, T) / max_v d(v, T),      d(v, T) = min_t d(v, t)
    B(v) = sum_s w(s) sum_t sigma_st(v) / sigma_st / sum_s w(s) |T_s|

``sigma_st`` counts shortest s–t paths and ``sigma_st(v)`` those through v
(Brandes 2008, subset betweenness); ``|T_s|`` is the number of sinks reachable
from s, so B is the weighted fraction of source–sink geodesics through v.
An optional per-step tolerance also counts near-optimal paths.
Random sink sets of the same size give each residue a baseline, the median
of its scores over those sets; the excess over it is the site-specific part
of B, and an empirical p-value says whether B stands out from them.

Paths to draw: :func:`traffic_paths` picks the geodesics that carry most of
this traffic; :func:`distal_paths` takes one from each most-distal residue.

Ligand nodes (from ``ProteinPathNetwork(ligands=...)``) carry paths and may
be sinks, but they are not sources, are not drawn into random sink sets, and
get no row in the profile: only protein residues are scored.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from itertools import count
from typing import Any, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from kinship.protein_path.ranking import classify_graph_nodes, is_ligand_node
from kinship.protein_path.representative import edge_key, pick_by_coverage
from kinship.protein_path.residues import resolve_residue_nodes

VALID_NULLS = {"random", "compact"}
PATH_MODES = ("traffic", "every_sink", "distal")
ROLE_COLORS = {
    "hub_bottleneck": "#e76f51",
    "bottleneck": "#6a3d9a",
    "hub": "#2a9d8f",
    "sink": "#000000",
    "other": "#b0b0b0",
}
# Sinks are drawn at this fixed sphere size so they are always visible and do
# not set the scale for the other residues.
SINK_SPHERE_SCALE = 0.6
TIE_TOLERANCE = 1e-9


@dataclass
class _SourceDAG:
    """Shortest-path DAG from one source, independent of the sink set."""

    order: List[int]
    preds: List[List[int]]
    sigma: List[float]
    dist: Dict[int, float]


def edge_length_getter(weighted: bool):
    """Return an ``(left, right, data) -> length`` callable."""
    if not weighted:
        return lambda _left, _right, _data: 1.0
    return lambda _left, _right, data: float(data.get("length", 1.0))


def _source_dag(adjacency, source: int, tolerance: float = 0.0) -> _SourceDAG:
    """Dijkstra distances, then the DAG of steps within ``tolerance`` of optimal.

    A step u→v is kept when ``d(u) + length(u, v) <= d(v) + tolerance``. With
    ``tolerance = 0`` this is the usual shortest-path DAG. Every kept
    predecessor is strictly closer to the source whenever ``tolerance`` is below
    the shortest edge, so the Dijkstra order is a topological order.
    """
    dist: Dict[int, float] = {}
    seen = {source: 0.0}
    order: List[int] = []
    tie = count()
    queue = [(0.0, next(tie), source)]
    while queue:
        distance, _, node = heapq.heappop(queue)
        if node in dist:
            continue
        dist[node] = distance
        order.append(node)
        for neighbor, length in adjacency[node]:
            candidate = distance + length
            if neighbor not in dist and candidate < seen.get(neighbor, np.inf):
                seen[neighbor] = candidate
                heapq.heappush(queue, (candidate, next(tie), neighbor))

    n = len(adjacency)
    preds: List[List[int]] = [[] for _ in range(n)]
    sigma = [0.0] * n
    sigma[source] = 1.0
    slack = tolerance + TIE_TOLERANCE
    for node in order[1:]:
        limit = dist[node] + slack
        for neighbor, length in adjacency[node]:
            if neighbor in dist and dist[neighbor] + length <= limit:
                preds[node].append(neighbor)
                sigma[node] += sigma[neighbor]
    return _SourceDAG(order=order, preds=preds, sigma=sigma, dist=dist)


def _check_tolerance(tolerance: float, adjacency) -> None:
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    if tolerance == 0:
        return
    shortest = min((length for edges in adjacency for _, length in edges), default=np.inf)
    if tolerance >= shortest:
        raise ValueError(
            f"tolerance must be below the shortest edge length ({shortest:g}) "
            "so near-optimal paths cannot loop"
        )


class _Engine:
    """All-source shortest-path DAGs, reused for every sink set."""

    def __init__(self, graph: nx.Graph, weighted: bool, tolerance: float = 0.0):
        self.nodes = list(graph.nodes)
        self.index = {node: i for i, node in enumerate(self.nodes)}
        self.ligands = {i for i, node in enumerate(self.nodes) if is_ligand_node(graph, node)}
        length = edge_length_getter(weighted)
        adjacency: List[List[tuple[int, float]]] = [[] for _ in self.nodes]
        for left, right, data in graph.edges(data=True):
            if left == right:
                continue
            value = length(left, right, data)
            adjacency[self.index[left]].append((self.index[right], value))
            adjacency[self.index[right]].append((self.index[left], value))
        _check_tolerance(tolerance, adjacency)
        self.tolerance = tolerance
        self.dags = [_source_dag(adjacency, i, tolerance) for i in range(len(self.nodes))]

    def distance_to_sinks(self, sinks: Sequence[int]) -> np.ndarray:
        """``d(v, T)``; ``inf`` when no sink is reachable."""
        distances = np.full(len(self.nodes), np.inf)
        for sink in sinks:
            for node, value in self.dags[sink].dist.items():
                if value < distances[node]:
                    distances[node] = value
        return distances

    def source_weights(self, sinks: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        distances = self.distance_to_sinks(sinks)
        weights = np.zeros(len(self.nodes))
        finite = np.isfinite(distances)
        finite[list(sinks)] = False
        finite[list(self.ligands)] = False
        if finite.any():
            farthest = distances[finite].max()
            if farthest > 0:
                weights[finite] = distances[finite] / farthest
        return distances, weights

    def betweenness(
        self,
        sinks: Sequence[int],
        weights: np.ndarray,
        edge_traffic: Optional[Dict[frozenset, float]] = None,
    ) -> np.ndarray:
        """Node scores ``B(v)``; also fills ``edge_traffic`` with the same share per edge."""
        sink_set = set(sinks)
        scores = np.zeros(len(self.nodes))
        total = 0.0
        for source, weight in enumerate(weights):
            if weight <= 0.0:
                continue
            dag = self.dags[source]
            reachable = sum(1 for sink in sink_set if sink in dag.dist)
            if not reachable:
                continue
            total += weight * reachable
            delta = dict.fromkeys(dag.order, 0.0)
            for node in reversed(dag.order):
                own = 1.0 if node in sink_set else 0.0
                coeff = (delta[node] + own) / dag.sigma[node]
                for pred in dag.preds[node]:
                    share = dag.sigma[pred] * coeff
                    delta[pred] += share
                    if edge_traffic is not None:
                        key = edge_key(pred, node)
                        edge_traffic[key] = edge_traffic.get(key, 0.0) + weight * share
                if node != source:
                    scores[node] += weight * delta[node]
        if edge_traffic is not None and total > 0:
            for key in edge_traffic:
                edge_traffic[key] /= total
        return scores / total if total > 0 else scores

    def compact_set(self, center: int, size: int) -> List[int]:
        """The ``size`` residues nearest to ``center`` (a random 'site')."""
        ranked = sorted(
            (item for item in self.dags[center].dist.items() if item[0] not in self.ligands),
            key=lambda item: (item[1], item[0]),
        )
        return [node for node, _ in ranked[:size]]


def _contact_degree(graph: nx.Graph) -> Dict[Any, int]:
    return {
        node: sum(
            1
            for neighbor in graph.neighbors(node)
            if "contact" in graph[node][neighbor].get("edge_kind", set())
        )
        for node in graph.nodes
    }


def _null_sink_sets(
    engine: _Engine,
    sinks: Sequence[int],
    n_null: int,
    null: str,
    rng: random.Random,
) -> List[List[int]]:
    sink_set = set(sinks)
    component: set[int] = set()
    for sink in sinks:
        component.update(engine.dags[sink].dist)
    pool = sorted(component - sink_set - engine.ligands)
    size = len(sinks)
    if len(pool) < size:
        return []
    sets = []
    for _ in range(n_null):
        if null == "random":
            sets.append(rng.sample(pool, size))
        else:
            sets.append(engine.compact_set(rng.choice(pool), size))
    return sets


def _roles(
    frame: pd.DataFrame,
    sinks: set[str],
    alpha: float,
    hub_quantile: float,
    use_null: bool,
) -> List[str]:
    contact = frame["contact_degree"]
    hub_cut = contact.quantile(hub_quantile) if len(contact) else 0
    if use_null:
        bottleneck = (frame["p"] < alpha) & (frame["betweenness_st"] > 0)
    else:
        positive = frame.loc[~frame["node_id"].isin(sinks), "betweenness_st"]
        cut = positive.quantile(hub_quantile) if len(positive) else 0.0
        bottleneck = (frame["betweenness_st"] >= cut) & (frame["betweenness_st"] > 0)
    hub = (contact >= hub_cut) & (contact > 0)
    roles = []
    for node, is_hub, is_neck in zip(frame["node_id"], hub, bottleneck):
        if node in sinks:
            roles.append("sink")
        elif is_hub and is_neck:
            roles.append("hub_bottleneck")
        elif is_neck:
            roles.append("bottleneck")
        elif is_hub:
            roles.append("hub")
        else:
            roles.append("other")
    return roles


def sink_communication_profile(
    graph: nx.Graph,
    sinks: Sequence[Any],
    *,
    weighted: bool = True,
    tolerance: float = 0.0,
    n_null: int = 100,
    null: str = "random",
    seed: Optional[int] = None,
    alpha: float = 0.05,
    hub_quantile: float = 0.8,
    _engine: Optional[_Engine] = None,
) -> pd.DataFrame:
    """Score every residue by distance-weighted source→sink betweenness.

    ``sinks`` accepts residue numbers, node ids, or ``(chain, number)`` pairs.
    ``tolerance`` also credits near-optimal paths: each step may be up to
    ``tolerance`` longer than the best step into that residue, so a k-step path
    is at most ``k * tolerance`` longer than the shortest. All such paths share
    the credit equally. It must be below the shortest edge length (1 for
    path-graph edges) and has no effect on unweighted graphs.
    ``null`` draws ``n_null`` sink sets of the same size either uniformly
    (``"random"``) or as the nearest nodes around a random center
    (``"compact"``, closer to the shape of a real binding site). Each residue
    gets ``null_median``, its median score over those sets (the traffic it
    would carry to a site elsewhere), ``excess = betweenness_st -
    null_median`` (the traffic it carries because the sinks are these), and
    ``p``, the fraction of sets, counting the observed one, scoring at least
    ``betweenness_st``. With ``n_null=0`` these are NaN and bottlenecks are
    the top ``1 - hub_quantile`` fraction of non-sink scores.

    Roles follow the hub/bottleneck split of Yu et al. (2007): hubs have
    contact-only degree in the top ``1 - hub_quantile`` fraction; bottlenecks
    have ``p < alpha``.
    """
    if null not in VALID_NULLS:
        raise ValueError(f"null must be one of {sorted(VALID_NULLS)}")
    if n_null < 0:
        raise ValueError("n_null must be >= 0")
    sink_nodes = resolve_residue_nodes(graph, sinks)
    if not sink_nodes:
        raise ValueError("No sink residues were found in the graph")

    engine = _engine or _Engine(graph, weighted, tolerance)
    sink_index = sorted(engine.index[node] for node in sink_nodes)
    distances, weights = engine.source_weights(sink_index)
    observed = engine.betweenness(sink_index, weights)

    null_sets = _null_sink_sets(engine, sink_index, n_null, null, random.Random(seed))
    use_null = bool(null_sets)
    if use_null:
        samples = np.vstack(
            [engine.betweenness(subset, engine.source_weights(subset)[1]) for subset in null_sets]
        )
        null_median = np.median(samples, axis=0)
        p = (1 + (samples >= observed - TIE_TOLERANCE).sum(axis=0)) / (len(null_sets) + 1)
    else:
        null_median = np.full(len(engine.nodes), np.nan)
        p = np.full(len(engine.nodes), np.nan)

    classes = classify_graph_nodes(graph)
    degree = dict(graph.degree())
    contact_degree = _contact_degree(graph)
    frame = pd.DataFrame(
        {
            "node_id": engine.nodes,
            "class": [classes.get(node, "isolated") for node in engine.nodes],
            "degree": [int(degree.get(node, 0)) for node in engine.nodes],
            "contact_degree": [contact_degree.get(node, 0) for node in engine.nodes],
            "dist_to_sink": distances,
            "source_weight": weights,
            "betweenness_st": observed,
            "null_median": null_median,
            "excess": observed - null_median,
            "p": p,
        }
    )
    frame = frame[[index not in engine.ligands for index in range(len(engine.nodes))]].copy()
    frame["role"] = _roles(frame, sink_nodes, alpha, hub_quantile, use_null)
    return frame.sort_values(
        ["betweenness_st", "contact_degree"], ascending=False
    ).reset_index(drop=True)


def _traffic_candidates(engine: _Engine, sinks: Sequence[int], weights: np.ndarray, traffic):
    """For each weighted source and reachable sink, the path carrying the most traffic."""
    candidates = []
    for source, weight in enumerate(weights):
        if weight <= 0.0:
            continue
        dag = engine.dags[source]
        best = {source: 0.0}
        back: Dict[int, int] = {}
        for node in dag.order[1:]:
            value, _, pred = max(
                (best[pred] + traffic.get(edge_key(pred, node), 0.0), engine.nodes[pred], pred)
                for pred in dag.preds[node]
            )
            best[node] = value
            back[node] = pred
        for sink in sinks:
            if sink == source or sink not in dag.dist:
                continue
            walk = [sink]
            while walk[-1] != source:
                walk.append(back[walk[-1]])
            candidates.append(walk[::-1])
    return candidates


def traffic_paths(
    graph: nx.Graph,
    sinks: Sequence[Any],
    *,
    top_n: int = 10,
    every_sink: bool = False,
    weighted: bool = True,
    tolerance: float = 0.0,
    _engine: Optional[_Engine] = None,
) -> List[tuple[str, List[str]]]:
    """Source→sink geodesics that together carry the most communication traffic.

    An edge's traffic is its share of the distance-weighted source→sink
    geodesics behind ``betweenness_st`` (the same paths, sources, and
    weights). Candidates are, for each source and sink, the geodesic with
    the most traffic. Up to ``top_n`` are chosen greedily, each adding the
    most traffic not yet covered; labels give the cumulative share covered.

    With ``every_sink=True`` each reachable sink first gets its best path, so
    at least one path ends at every sink (more than ``top_n`` when there are
    more sinks). Otherwise a sink that carries little traffic may get none.
    """
    sink_nodes = resolve_residue_nodes(graph, sinks)
    if not sink_nodes or top_n <= 0:
        return []
    engine = _engine or _Engine(graph, weighted, tolerance)
    sink_index = sorted(engine.index[node] for node in sink_nodes)
    _, weights = engine.source_weights(sink_index)
    traffic: Dict[frozenset, float] = {}
    engine.betweenness(sink_index, weights, edge_traffic=traffic)
    candidates = _traffic_candidates(engine, sink_index, weights, traffic)
    if not candidates:
        return []

    required = []
    if every_sink:
        inbound = {
            sink: sum(value for edge, value in traffic.items() if sink in edge) for sink in sink_index
        }
        for sink in sorted(sink_index, key=lambda sink: (-inbound[sink], engine.nodes[sink])):
            required.append([index for index, path in enumerate(candidates) if path[-1] == sink])
    picked = pick_by_coverage(candidates, traffic, top_n, required=required)
    labeled = []
    for index, coverage in picked:
        path = [engine.nodes[node] for node in candidates[index]]
        labeled.append((f"traffic: {path[0]} -> {path[-1]}, covers {coverage:.0%}", path))
    return labeled


def distal_paths(
    graph: nx.Graph,
    profile: pd.DataFrame,
    sinks: Sequence[Any],
    *,
    top_n: int = 10,
    weighted: bool = True,
    tolerance: float = 0.0,
    _engine: Optional[_Engine] = None,
) -> List[tuple[str, List[str]]]:
    """One geodesic per most-distal source, ending at its nearest sink.

    The ``top_n`` residues farthest from the sinks each give one path, so
    sinks that are nearest to none of them get no path. Among tied shortest
    paths, each step back from the sink takes the predecessor with the
    highest ``betweenness_st`` (then node id), so the drawn path follows the
    dominant route and is deterministic.
    """
    sink_nodes = resolve_residue_nodes(graph, sinks)
    if not sink_nodes or top_n <= 0:
        return []
    engine = _engine or _Engine(graph, weighted, tolerance)
    score = dict(zip(profile["node_id"], profile["betweenness_st"]))
    sink_index = [engine.index[node] for node in sorted(sink_nodes)]

    candidates = profile[
        np.isfinite(profile["dist_to_sink"]) & ~profile["node_id"].isin(sink_nodes)
    ].sort_values(["dist_to_sink", "node_id"], ascending=[False, True])

    chosen: List[tuple[str, List[str]]] = []
    seen: set[tuple[str, ...]] = set()
    for node, distance in zip(candidates["node_id"], candidates["dist_to_sink"]):
        if len(chosen) >= top_n:
            break
        dag = engine.dags[engine.index[node]]
        target = min(
            (sink for sink in sink_index if sink in dag.dist),
            key=lambda sink: (dag.dist[sink], engine.nodes[sink]),
        )
        walk = [target]
        while dag.preds[walk[-1]]:
            walk.append(
                max(
                    dag.preds[walk[-1]],
                    key=lambda pred: (score.get(engine.nodes[pred], 0.0), engine.nodes[pred]),
                )
            )
        path = [engine.nodes[i] for i in reversed(walk)]
        key = tuple(path)
        if len(path) < 2 or key in seen:
            continue
        seen.add(key)
        chosen.append((f"source:{node} d={distance:.2f}", path))
    return chosen
