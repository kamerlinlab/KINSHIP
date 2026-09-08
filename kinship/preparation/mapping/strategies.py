"""Mapping strategies shared by conservation workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kinship.alignment.msa import MSAAligner
from kinship.alignment.residue_mapping import ResidueMapper
from kinship.alignment.structural import StructuralAligner
from kinship.preparation.models import PreparedDataset


class MappingStrategy(Protocol):
    name: str

    def prepare(self, dataset: PreparedDataset) -> None:
        ...


@dataclass
class IdentityMapping:
    name: str = "identity"

    def prepare(self, dataset: PreparedDataset) -> None:
        dataset.mappings[self.name] = {
            source_id: {endpoint.identity: endpoint.identity for endpoint in source.endpoints}
            for source_id, source in dataset.sources.items()
        }


@dataclass
class SequenceMapping:
    """Create or attach an MSA-backed residue mapper."""

    mapper: object = None
    muscle_path: str = "muscle"
    reference_id: str | None = None
    name: str = "sequence"

    def prepare(self, dataset: PreparedDataset) -> None:
        mapper = self.mapper
        if mapper is None:
            if len(dataset.sources) < 2:
                raise ValueError("Sequence mapping requires at least two sources")
            msa = MSAAligner(muscle_path=self.muscle_path).align_pdb_files(
                [source.source.topology for source in dataset.sources.values()]
            )
            mapper = ResidueMapper(msa, reference=self.reference_id)
        dataset.mappings[self.name] = mapper


@dataclass
class StructuralMapping:
    reference_id: str
    name: str = "structural"

    def prepare(self, dataset: PreparedDataset) -> None:
        if self.reference_id not in dataset.sources:
            raise KeyError(f"Unknown reference source: {self.reference_id}")
        aligner = StructuralAligner()
        reference = dataset.sources[self.reference_id].source.topology
        mappings = {}
        for source_id, prepared in dataset.sources.items():
            if source_id == self.reference_id:
                continue
            result = aligner.align(reference, prepared.source.topology)
            mappings[source_id] = dict(result.aligned_pairs)
            dataset.transforms[source_id] = (result.rotation, result.translation)
        dataset.mappings[self.name] = mappings


@dataclass
class SpatialMapping:
    transforms: dict
    name: str = "spatial"

    def prepare(self, dataset: PreparedDataset) -> None:
        dataset.transforms.update(self.transforms)
        dataset.mappings[self.name] = {"transforms": tuple(self.transforms)}


@dataclass
class CompositeMapping:
    strategies: tuple[MappingStrategy, ...]
    name: str = "composite"

    def prepare(self, dataset: PreparedDataset) -> None:
        for strategy in self.strategies:
            strategy.prepare(dataset)
        dataset.mappings[self.name] = tuple(strategy.name for strategy in self.strategies)
