"""Identity, sequence, structural, and spatial conservation strategies."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping

from kinship.analysis.conservation.base import ConservationRecord, ConservationResult
from kinship.contacts.contact_result import ContactResult


def _collect(results, key_function, method: str, metadata=None) -> ConservationResult:
    observed = defaultdict(set)
    representatives = {}
    for source_id, result in results.items():
        for interaction in result.interactions:
            key = key_function(source_id, interaction)
            if key is None:
                continue
            observed[key].add(source_id)
            representatives.setdefault(key, interaction)
    denominator = max(1, len(results))
    records = tuple(
        ConservationRecord(
            key=key,
            score=len(sources) / denominator,
            structures=tuple(sorted(sources)),
            representative=representatives[key],
        )
        for key, sources in sorted(observed.items(), key=lambda item: repr(item[0]))
    )
    return ConservationResult(method=method, records=records, metadata=metadata or {})


@dataclass
class IdentityConservation:
    name: str = "identity"

    def analyze(self, results: Mapping[str, ContactResult]) -> ConservationResult:
        return _collect(results, lambda _, interaction: interaction.key, self.name)


@dataclass
class SequenceConservation:
    mapper: Any
    reference: str | None = None
    name: str = "sequence"

    def analyze(self, results: Mapping[str, ContactResult]) -> ConservationResult:
        reference = self.reference or getattr(self.mapper, "reference", None)

        def mapped_key(source_id, interaction):
            first = self.mapper.map_residue(
                source_id, reference, int(interaction.endpoint1.number), chain=interaction.endpoint1.chain
            )
            second = self.mapper.map_residue(
                source_id, reference, int(interaction.endpoint2.number), chain=interaction.endpoint2.chain
            )
            if first is None or second is None:
                return None
            endpoints = tuple(sorted((
                (interaction.endpoint1.kind.value, first, interaction.endpoint1.part),
                (interaction.endpoint2.kind.value, second, interaction.endpoint2.part),
            ), key=repr))
            return endpoints + (interaction.interaction_type.value,)

        return _collect(results, mapped_key, self.name, {"reference": reference})


@dataclass
class StructuralConservation:
    """Map endpoint numbers using per-source target-to-reference mappings."""

    mappings: Mapping[str, Mapping[int, int]]
    reference: str
    name: str = "structural"

    def analyze(self, results: Mapping[str, ContactResult]) -> ConservationResult:
        def mapped_key(source_id, interaction):
            mapping = self.mappings.get(source_id, {})
            first = int(interaction.endpoint1.number)
            second = int(interaction.endpoint2.number)
            if source_id != self.reference:
                first = mapping.get(first)
                second = mapping.get(second)
            if first is None or second is None:
                return None
            endpoints = tuple(sorted((
                (interaction.endpoint1.kind.value, first, interaction.endpoint1.part),
                (interaction.endpoint2.kind.value, second, interaction.endpoint2.part),
            ), key=repr))
            return endpoints + (interaction.interaction_type.value,)

        return _collect(results, mapped_key, self.name, {"reference": self.reference})


@dataclass
class SpatialSiteConservation:
    """Conserved water sites and water edges across superposed structures.

    Waters are the ones in each result's contacts unless
    ``coordinates_by_structure`` is given. Each result is superposed onto the
    first through its topology (``topologies``, or the file the result was
    computed from); see :func:`kinship.watcon.conservation.spatial_conservation`.
    """

    coordinates_by_structure: Mapping[str, Any] | None = None
    topologies: Mapping[str, str] | None = None
    site_cutoff: float = 1.5
    min_conservation: float = 0.5
    local_density_radius: float | None = 6.0
    transforms: Mapping[str, Any] | None = None
    match_residues: bool = True
    min_samples: int = 10
    name: str = "spatial_site"

    def analyze(self, results: Mapping[str, ContactResult]) -> ConservationResult:
        from kinship.preparation.prep_topology import coordinate_file
        from kinship.watcon.conservation import spatial_conservation

        topologies = self.topologies or {
            source: coordinate_file(result.source_file) for source, result in results.items()
        }
        water = spatial_conservation(
            {source: result.interactions for source, result in results.items()},
            topologies,
            coordinates_by_structure=self.coordinates_by_structure,
            transforms=self.transforms,
            match_residues=self.match_residues,
            site_cutoff=self.site_cutoff,
            min_conservation=self.min_conservation,
            local_density_radius=self.local_density_radius,
            min_samples=self.min_samples,
        )
        records = tuple(
            ConservationRecord(
                key=key,
                score=float(score),
                structures=(),
                metadata={"spatial_site": True},
            )
            for key, score in water.edge_conservation.items()
        )
        return ConservationResult(
            method=self.name,
            records=records,
            metadata={"water_result": water, "site_conservation": water.site_conservation},
        )
