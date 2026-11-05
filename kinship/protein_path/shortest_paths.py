"""Unweighted shortest paths on a residue graph."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd

from kinship.protein_path.constants import VALID_RESIDUE_REQUIRE


def _residue_number(node_id: str, data: Mapping[str, Any]) -> Optional[int]:
    if data.get("number") is not None:
        try:
            return int(data["number"])
        except (TypeError, ValueError):
            return None
    parts = str(node_id).split("-")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def resolve_residue_nodes(graph: nx.Graph, residues: Sequence[Any]) -> set[str]:
    """Map residue numbers, node ids, (chain, number) pairs, or ligand names to graph nodes.

    A ligand name (``"GTP"``) selects every ligand node with that residue name.
    """
    found: set[str] = set()
    for spec in residues:
        if spec is None:
            continue
        if isinstance(spec, str) and spec in graph:
            found.add(spec)
            continue
        if isinstance(spec, str) and not spec.strip().lstrip("-").isdigit():
            found.update(
                node
                for node, data in graph.nodes(data=True)
                if data.get("kind") == "ligand" and str(data.get("name", "")).upper() == spec.upper()
            )
            continue
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            chain, number = str(spec[0]), int(spec[1])
            found.update(
                node
                for node, data in graph.nodes(data=True)
                if _residue_number(node, data) == number
                and str(data.get("chain", "")) == chain
            )
            continue
        try:
            number = int(spec)
        except (TypeError, ValueError):
            continue
        found.update(
            node
            for node, data in graph.nodes(data=True)
            if _residue_number(node, data) == number
        )
    return found


def _shortest_path(graph: nx.Graph, source: str, target: str) -> Optional[List[str]]:
    try:
        return nx.shortest_path(graph, source, target)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def _canonical_path(path: Sequence[str]) -> tuple[str, ...]:
    forward = tuple(path)
    backward = tuple(reversed(path))
    return min(forward, backward)


def _prefer_shorter(candidate: List[str], best: Optional[List[str]]) -> bool:
    return best is None or (len(candidate), candidate) < (len(best), best)


def _pair_uses_seeds(
    from_start: Mapping[str, int],
    distances: Mapping[str, Mapping[str, int]],
    end: str,
    pair_length: int,
    seeds: set[str],
    require: str,
) -> bool:
    hits = []
    for seed in seeds:
        hit = (
            seed in from_start
            and end in distances.get(seed, {})
            and from_start[seed] + distances[seed][end] == pair_length
        )
        hits.append(hit)
    return all(hits) if require == "all" else any(hits)


def shortest_paths_through_residues(
    graph: nx.Graph,
    residues: Sequence[Any],
    *,
    require: str = "any",
) -> List[List[str]]:
    """Unique shortest paths that contain the listed residues."""
    if require not in VALID_RESIDUE_REQUIRE:
        raise ValueError(f"require must be one of {sorted(VALID_RESIDUE_REQUIRE)}")
    seeds = resolve_residue_nodes(graph, residues)
    if not seeds:
        return []
    if require == "all":
        for spec in residues:
            if spec is not None and not resolve_residue_nodes(graph, [spec]):
                return []

    distances = dict(nx.all_pairs_shortest_path_length(graph))
    nodes = list(graph.nodes)
    seen: set[tuple[str, ...]] = set()
    paths: List[List[str]] = []
    for index, start in enumerate(nodes):
        from_start = distances.get(start, {})
        for end in nodes[index + 1 :]:
            if end not in from_start:
                continue
            pair_length = from_start[end]
            if not _pair_uses_seeds(
                from_start, distances, end, pair_length, seeds, require
            ):
                continue
            for path in nx.all_shortest_paths(graph, start, end):
                present = set(path)
                keep = seeds <= present if require == "all" else bool(present & seeds)
                if not keep:
                    continue
                key = _canonical_path(path)
                if key in seen:
                    continue
                seen.add(key)
                paths.append(list(path))
    return paths


def shortest_path_subgraph_for_residues(
    graph: nx.Graph,
    residues: Sequence[Any],
    *,
    require: str = "any",
) -> nx.Graph:
    """Union of all-pairs unweighted shortest paths that contain the seed residues."""
    subgraph = graph.__class__()
    for path in shortest_paths_through_residues(graph, residues, require=require):
        for node in path:
            if node in graph and not subgraph.has_node(node):
                subgraph.add_node(node, **graph.nodes[node])
        for left, right in zip(path, path[1:]):
            if graph.has_edge(left, right) and not subgraph.has_edge(left, right):
                subgraph.add_edge(left, right, **graph.edges[left, right])
    if require == "any":
        for seed in resolve_residue_nodes(graph, residues):
            if seed in graph and not subgraph.has_node(seed):
                subgraph.add_node(seed, **graph.nodes[seed])
    return subgraph


def shortest_path_via_node(
    graph: nx.Graph,
    node: str,
    seeds: Sequence[str],
) -> Optional[List[str]]:
    """Shortest path that visits ``node`` and connects it to the seed set.

    Prefers seed → node → other seed. Falls back to the nearest seed.
    """
    if node not in graph:
        return None
    to_seed = []
    for seed in seeds:
        path = _shortest_path(graph, node, seed)
        if path is not None:
            to_seed.append(path)
    if not to_seed:
        return None

    best: Optional[List[str]] = None
    for left in to_seed:
        toward_node = list(reversed(left))
        for right in to_seed:
            if left[-1] == right[-1]:
                continue
            candidate = toward_node[:-1] + right
            if _prefer_shorter(candidate, best):
                best = candidate
    return best if best is not None else min(to_seed, key=len)


def shortest_path_via_edge(
    graph: nx.Graph,
    left: str,
    right: str,
    seeds: Sequence[str],
) -> Optional[List[str]]:
    """Shortest seed-connecting walk that uses the edge ``left``—``right``."""
    if not graph.has_edge(left, right):
        return None
    best: Optional[List[str]] = None
    for start_node, end_node in ((left, right), (right, left)):
        for seed_a in seeds:
            prefix = _shortest_path(graph, seed_a, start_node)
            if prefix is None or end_node in prefix:
                continue
            for seed_b in seeds:
                suffix = _shortest_path(graph, end_node, seed_b)
                if suffix is None or start_node in suffix:
                    continue
                candidate = prefix + suffix
                if _prefer_shorter(candidate, best):
                    best = candidate
    return (
        best
        or shortest_path_via_node(graph, left, seeds)
        or shortest_path_via_node(graph, right, seeds)
    )


def _record_labeled_path(
    label: str,
    path: Optional[List[str]],
    seen: set[tuple[str, ...]],
    chosen: List[Tuple[str, List[str]]],
) -> bool:
    if not path or len(path) < 2:
        return False
    key = _canonical_path(path)
    if key in seen:
        return False
    seen.add(key)
    chosen.append((label, list(path)))
    return True


def paths_for_top_ranked(
    graph: nx.Graph,
    ranked: pd.DataFrame,
    seeds: Sequence[str],
    *,
    top_n: int = 10,
    exclude_seeds: bool = True,
    walk_graph: Optional[nx.Graph] = None,
) -> List[Tuple[str, List[str]]]:
    """One representative path per top degree node and top edge-betweenness edge."""
    walker = walk_graph if walk_graph is not None else graph
    hubs = ranked
    if exclude_seeds and not hubs.empty:
        hubs = hubs[~hubs["node_id"].isin(set(seeds))]

    chosen: List[Tuple[str, List[str]]] = []
    seen: set[tuple[str, ...]] = set()
    if not hubs.empty and "degree" in hubs.columns:
        for node in hubs.sort_values("degree", ascending=False)["node_id"].head(top_n):
            _record_labeled_path(
                f"degree:{node}",
                shortest_path_via_node(walker, node, seeds),
                seen,
                chosen,
            )
    if not hubs.empty and "betweenness" in hubs.columns:
        for node in hubs.sort_values("betweenness", ascending=False)["node_id"].head(top_n):
            _record_labeled_path(
                f"betweenness:{node}",
                shortest_path_via_node(walker, node, seeds),
                seen,
                chosen,
            )
    if not graph.number_of_edges():
        return chosen

    edge_scores = nx.edge_betweenness_centrality(graph, weight=None)
    added_edges = 0
    for left, right in sorted(edge_scores, key=edge_scores.get, reverse=True):
        if added_edges >= top_n:
            break
        if _record_labeled_path(
            f"edge_betweenness:{left}--{right}",
            shortest_path_via_edge(walker, left, right, seeds),
            seen,
            chosen,
        ):
            added_edges += 1
    return chosen


def seed_pair_shortest_paths(
    graph: nx.Graph, residues: Sequence[Any]
) -> List[List[str]]:
    """Shortest paths connecting every pair of listed seed residues."""
    seeds = sorted(resolve_residue_nodes(graph, residues))
    if len(seeds) < 2:
        return []
    seen: set[tuple[str, ...]] = set()
    paths: List[List[str]] = []
    for index, start in enumerate(seeds):
        if start not in graph:
            continue
        for end in seeds[index + 1 :]:
            if end not in graph or not nx.has_path(graph, start, end):
                continue
            for path in nx.all_shortest_paths(graph, start, end):
                key = _canonical_path(path)
                if key in seen:
                    continue
                seen.add(key)
                paths.append(list(path))
    return paths


seed_pair_geodesics = seed_pair_shortest_paths


def _is_subpath(shorter: Sequence[str], longer: Sequence[str]) -> bool:
    if len(shorter) >= len(longer):
        return list(shorter) == list(longer)
    window = len(shorter)
    shorter_list = list(shorter)
    for sequence in (list(longer), list(reversed(longer))):
        for start in range(len(sequence) - window + 1):
            if sequence[start : start + window] == shorter_list:
                return True
    return False


def maximal_shortest_paths(paths: Sequence[Sequence[str]]) -> List[List[str]]:
    """Drop shortest paths that are contiguous subpaths of a longer one."""
    kept: List[List[str]] = []
    for path in sorted((list(item) for item in paths), key=len, reverse=True):
        if any(_is_subpath(path, existing) for existing in kept):
            continue
        kept.append(path)
    return kept


def select_paths_for_pymol(
    paths: Sequence[Sequence[str]],
    *,
    n_paths: Optional[int] = 10,
    min_hops: int = 2,
    maximal_only: bool = False,
    seed_ids: Optional[set[str]] = None,
    endpoints: str = "any",
) -> List[List[str]]:
    """Keep a small, loadable subset of shortest paths for PyMOL."""
    if endpoints not in {"any", "seeds"}:
        raise ValueError("endpoints must be 'any' or 'seeds'")
    if min_hops < 1:
        raise ValueError("min_hops must be >= 1")
    if n_paths is not None and n_paths < 0:
        raise ValueError("n_paths must be >= 0 or None")

    selected = [list(path) for path in paths if len(path) >= 2]
    if endpoints == "seeds":
        if not seed_ids:
            return []
        selected = [
            path
            for path in selected
            if path[0] in seed_ids and path[-1] in seed_ids
        ]
    if maximal_only:
        selected = maximal_shortest_paths(selected)
    selected = [path for path in selected if len(path) - 1 >= min_hops]
    selected.sort(key=lambda path: (len(path) - 1, path[0], path[-1]))
    if n_paths is not None:
        selected = selected[:n_paths]
    return selected
