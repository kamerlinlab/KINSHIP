"""Common contracts for scientifically distinct conservation methods."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from kinship.contacts.contact_result import ContactResult
from kinship.core.interaction import Interaction


@dataclass(frozen=True)
class ConservationRecord:
    key: Any
    score: float
    structures: tuple[str, ...]
    representative: Interaction | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConservationResult:
    method: str
    records: tuple[ConservationRecord, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def conserved(self, threshold: float = 0.5) -> tuple[ConservationRecord, ...]:
        return tuple(record for record in self.records if record.score >= threshold)


class ConservationStrategy(Protocol):
    name: str

    def analyze(self, results: Mapping[str, ContactResult]) -> ConservationResult:
        ...
