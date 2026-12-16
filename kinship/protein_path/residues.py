"""Map residue specs (numbers, node ids, (chain, number) pairs, ligand names) to graph nodes."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import networkx as nx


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
