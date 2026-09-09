"""Input and prepared-data contracts shared by every workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from MDAnalysis import Universe

from kinship.core.endpoints import Endpoint


@dataclass(frozen=True)
class InputSource:
    source_id: str
    topology: str
    trajectory: Optional[str] = None
    selection: str = "all"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InputCollection:
    sources: tuple[InputSource, ...]

    @classmethod
    def from_sources(cls, sources: Iterable[InputSource]) -> "InputCollection":
        values = tuple(sources)
        if not values:
            raise ValueError("At least one input source is required")
        ids = [source.source_id for source in values]
        if len(ids) != len(set(ids)):
            raise ValueError("Input source IDs must be unique")
        return cls(values)


@dataclass
class PreparedSource:
    source: InputSource
    universe: Universe
    endpoints: tuple[Endpoint, ...]
    endpoint_atoms: Mapping[tuple, tuple[int, ...]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedDataset:
    sources: dict[str, PreparedSource]
    mappings: dict[str, Any] = field(default_factory=dict)
    transforms: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    def __iter__(self):
        return iter(self.sources.values())
