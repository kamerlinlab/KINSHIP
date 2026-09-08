"""Unified loading and molecule classification before contact detection."""

from __future__ import annotations

from typing import Optional

from MDAnalysis import Universe

from kinship.chemistry import DEFAULT_CHEMISTRY, ChemistryRegistry
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.preparation.models import InputCollection, PreparedDataset, PreparedSource


class PreparationPipeline:
    def __init__(self, chemistry: ChemistryRegistry = DEFAULT_CHEMISTRY) -> None:
        self.chemistry = chemistry

    def prepare(self, inputs: InputCollection, mapping_strategy=None) -> PreparedDataset:
        prepared: dict[str, PreparedSource] = {}
        for source in inputs.sources:
            universe = (
                Universe(source.topology, source.trajectory)
                if source.trajectory
                else Universe(source.topology)
            )
            endpoints = []
            endpoint_atoms = {}
            selected_residues = universe.select_atoms(source.selection).residues
            for residue in selected_residues:
                kind = self.chemistry.kind_for(residue.resname)
                if kind == MoleculeKind.OTHER and residue.resname.upper() == "WCL":
                    kind = MoleculeKind.WATER_SITE
                chain = ""
                if len(residue.atoms):
                    atom = residue.atoms[0]
                    chain = str(getattr(atom, "chainID", "") or atom.segid or "")
                endpoint = Endpoint(
                    kind=kind,
                    name=residue.resname,
                    number=int(residue.resid),
                    chain=chain,
                    part="whole",
                    attributes={"source_id": source.source_id},
                )
                endpoints.append(endpoint)
                endpoint_atoms[endpoint.identity] = tuple(int(index) for index in residue.atoms.indices)
            prepared[source.source_id] = PreparedSource(
                source=source,
                universe=universe,
                endpoints=tuple(endpoints),
                endpoint_atoms=endpoint_atoms,
                metadata={"n_frames": len(universe.trajectory)},
            )
        dataset = PreparedDataset(prepared)
        if mapping_strategy is not None:
            mapping_strategy.prepare(dataset)
        return dataset
