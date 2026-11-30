"""MSA-aware network subtraction for aligned KIN networks."""

from typing import Dict, List, Mapping, Optional, Set, Tuple, Union

from kinship.alignment.residue_mapping import ResidueMapper
from kinship.core.contact_result import ContactResult
from kinship.kin._msa_positions import StructurePositions, is_ligand_position, position_order
from kinship.alignment.superposition import superpose
from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.contacts.detectors.base import names_clause, residue_atoms
from kinship.core.endpoints import MoleculeKind
from kinship.preparation.prep_topology import coordinate_file


def subtract_aligned(
    results: Mapping[str, ContactResult],
    mapper: ResidueMapper,
    network_a: Union[str, List[str]],
    network_b: Union[str, List[str]],
    name_a: Optional[str] = None,
    name_b: Optional[str] = None,
    match_type: bool = True,
    site_cutoff: float = 1.5,
    tolerance: Optional[float] = None,
    cutoffs: Optional[Mapping[str, float]] = None,
):
    """Contacts in ``network_a`` whose MSA columns are absent from ``network_b``.

    See ``KINNetwork.subtract`` for the matching rules, ``b_distance`` and
    ``tolerance``. ``cutoffs`` maps the distance-only types ("vdw",
    "hydrophobic") to the detector cutoffs used for ``tolerance``.
    """
    from kinship.visualization.network_operations import (
        NetworkOperationResult,
        _record_from_interaction,
        spatial_water_difference,
    )

    names_a = _structure_names(network_a)
    names_b = _structure_names(network_b)
    _require_structures(results, mapper, names_a + names_b)
    keys_a, records_a = _msa_contacts(results, mapper, names_a, match_type)
    keys_b, records_b = _msa_contacts(results, mapper, names_b, match_type)
    label_a = name_a or ",".join(names_a)
    label_b = name_b or ",".join(names_b)
    contacts = []
    partner = _PartnerGeometry(results, mapper, names_b)
    for key in keys_a - keys_b:
        if _same_packing_contact(key, records_a, records_b):
            continue
        contact = dict(records_a[key])
        contact["b_distance"], contact["b_structure"] = partner.closest(contact)
        if _within_tolerance(contact, cutoffs or {}, tolerance):
            continue
        contact["source"] = label_a
        contacts.append(contact)
    reference = _reference_structure(results, names_a + names_b)
    kept = spatial_water_difference(
        _water_entries(results, mapper, names_a, match_type, reference),
        _water_entries(results, mapper, names_b, match_type, reference),
        site_cutoff,
    )
    for interaction, _rotation, _translation, key in kept:
        contact = _record_from_interaction(interaction, identity=True)
        columns = [item[0] for item in key[0]] if key else []
        contact["msa_pos1"] = columns[0] if columns else None
        contact["msa_pos2"] = columns[1] if len(columns) > 1 else None
        contact["source"] = label_a
        contacts.append(contact)
    contacts.sort(key=lambda item: (
        position_order(item.get("msa_pos1")), position_order(item.get("msa_pos2")), item["type"]
    ))
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"{label_a} - {label_b}",
        source_networks=[label_a, label_b],
    )


def _structure_names(names: Union[str, List[str]]) -> List[str]:
    if isinstance(names, str):
        return [names]
    return list(names)


def _require_structures(results, mapper: ResidueMapper, names: List[str]) -> None:
    missing = [name for name in names if name not in results or name not in mapper.msa.names]
    if missing:
        known = ", ".join(results)
        raise ValueError(f"Unknown structure(s) {missing}. This network has: {known}")


def _column_of(mapper: ResidueMapper, structure: str):
    """``column_of(number, chain)`` for :class:`StructurePositions`."""
    return lambda number, chain: mapper.column(structure, number, chain=chain)


def _msa_contacts(
    results: Mapping[str, ContactResult],
    mapper: ResidueMapper,
    structures: List[str],
    match_type: bool,
) -> Tuple[Set, Dict]:
    """MSA-column keys for every contact in ``structures``."""
    records = {}
    for structure in structures:
        position = StructurePositions(
            results[structure].interactions, _column_of(mapper, structure)
        )
        for interaction in results[structure].interactions:
            first = position(interaction.endpoint1)
            second = position(interaction.endpoint2)
            if first is None or second is None:
                continue
            if position_order(first) <= position_order(second):
                low, high = first, second
                low_end, high_end = interaction.endpoint1, interaction.endpoint2
            else:
                low, high = second, first
                low_end, high_end = interaction.endpoint2, interaction.endpoint1
            int_type = interaction.interaction_type.to_string()
            key = (low, high, int_type) if match_type else (low, high)
            records.setdefault(key, {
                "msa_pos1": low,
                "msa_pos2": high,
                "res1": low_end.number,
                "res2": high_end.number,
                "res1_name": low_end.name,
                "res2_name": high_end.name,
                "res1_chain": low_end.chain,
                "res2_chain": high_end.chain,
                "type": int_type,
                "distance": float(interaction.distance),
                "res1_part": low_end.part,
                "res2_part": high_end.part,
                "structure": structure,
                "interaction": interaction,
            })
    return set(records), records


def _reference_structure(results: Mapping[str, ContactResult], names: List[str]):
    """(structure ID, coordinate file) of the first structure with coordinates, or None."""
    for name in names:
        path = coordinate_file(results[name].source_file)
        if path:
            return name, path
    return None


def _aligned_frame_transform(results, mapper: ResidueMapper, reference, structure: str):
    """Rotation and translation placing ``structure`` on the reference, fit on CA atoms per MSA column.

    Residue numbers differ between homologs, so they are matched by column.
    """
    if reference is None:
        return None, None
    reference_name, reference_path = reference
    path = coordinate_file(results[structure].source_file)
    if path is None or structure == reference_name:
        return None, None
    reference_columns = {
        column: residue for residue, column in mapper.columns_by_residue(reference_name).items()
    }
    pairs = [
        (reference_columns[column], residue)
        for residue, column in mapper.columns_by_residue(structure).items()
        if column in reference_columns
    ]
    placed = superpose(reference_path, path, residue_pairs=pairs)
    return placed.rotation, placed.translation


_PACKING_TYPES = {"hydrophobic", "vdw"}
_SIDECHAIN_PARTS = {"sc", "wc"}


def _sidechain_packing(record: Dict) -> bool:
    """Hydrophobic contacts are side chain. Van der Waals must involve both."""
    if record["type"] == "hydrophobic":
        return True
    return (
        record.get("res1_part") in _SIDECHAIN_PARTS
        and record.get("res2_part") in _SIDECHAIN_PARTS
    )


def _same_packing_contact(key, records_a: Dict, records_b: Dict) -> bool:
    """True when both structures have the same side-chain packing contact.

    Hydrophobic contacts use the closest side-chain carbons at 4.0 Å. Van der
    Waals is the fallback and uses any heavy atoms out to 4.5 Å, so coordinate
    error near 4.0 Å flips the label. The stored distances measure different
    atoms and cannot be compared. Matching the columns, and requiring both
    side chains, removes that flip. Backbone and side-chain–backbone van der
    Waals contacts, and hydrogen bonds, stay in the difference. A substitution
    out of the hydrophobic set, or a whole-residue van der Waals contact whose
    side chains meet only the opposite backbone, is dropped as the same contact.
    """
    if len(key) != 3 or key[2] not in _PACKING_TYPES:
        return False
    low, high, kind = key
    other = (_PACKING_TYPES - {kind}).pop()
    match = records_b.get((low, high, other))
    if match is None:
        return False
    return _sidechain_packing(records_a[key]) and _sidechain_packing(match)


# Atoms each detector measures, so b_distance is comparable with its cutoff.
_PART_ATOMS = {
    "mc": "name N CA C O OXT",
    "sc": "not name H* N CA C O",
}
_HEAVY_ATOMS = "not name H*"
_HYDROPHOBIC_ATOMS = "name C* and not name CA C"


def _atom_clause(contact_type: str, part: Optional[str], residue_name: str) -> str:
    """Atoms of one part: protein by name, a nucleotide's backbone and base from the registry."""
    chemistry = DEFAULT_CHEMISTRY.get(residue_name)
    if chemistry is not None and chemistry.kind == MoleculeKind.NUCLEIC_ACID:
        if contact_type == "hydrophobic":
            return names_clause(chemistry.hydrophobic_atoms)
        backbone = names_clause(chemistry.backbone_atoms)
        parts = {"mc": f"{backbone} and not name H*", "sc": f"not name H* and not {backbone}"}
        return parts.get(part, _HEAVY_ATOMS)
    if contact_type == "hydrophobic":
        return _HYDROPHOBIC_ATOMS
    return _PART_ATOMS.get(part, _HEAVY_ATOMS)


class _PartnerGeometry:
    """Closest distance between the residues on a contact's MSA columns in other structures."""

    def __init__(self, results, mapper: ResidueMapper, names: List[str]):
        self.results = results
        self.mapper = mapper
        self.names = names
        self._universes = {}

    def _universe(self, structure: str):
        if structure not in self._universes:
            path = coordinate_file(self.results[structure].source_file)
            universe = None
            if path:
                try:
                    from MDAnalysis import Universe

                    universe = Universe(path)
                except Exception:
                    universe = None
            self._universes[structure] = universe
        return self._universes[structure]

    def _residue(self, universe, structure: str, column: int, contact_type: str, part: Optional[str]):
        """Atoms of ``part`` of the residue on ``column``, in that residue's own chain."""
        resid = self.mapper.residue_at(structure, column)
        if resid is None:
            return None
        chain = self.mapper.chain_at(structure, column) or ""
        residue = residue_atoms(universe, resid, chain)
        if len(residue) == 0 and chain:
            chain = ""
            residue = residue_atoms(universe, resid, chain)
        if len(residue) == 0:
            return residue
        clause = _atom_clause(contact_type, part, str(residue.resnames[0]))
        return residue_atoms(universe, resid, chain, clause)

    def closest(self, contact: Dict) -> Tuple[Optional[float], Optional[str]]:
        """(distance in Å, structure) over ``names``, or (None, None) without coordinates."""
        from MDAnalysis.lib.distances import distance_array

        best = (None, None)
        if is_ligand_position(contact["msa_pos1"]) or is_ligand_position(contact["msa_pos2"]):
            return best  # A ligand has no MSA column to look up in the other structures.
        for structure in self.names:
            universe = self._universe(structure)
            if universe is None:
                continue
            first = self._residue(universe, structure, contact["msa_pos1"], contact["type"], contact.get("res1_part"))
            second = self._residue(universe, structure, contact["msa_pos2"], contact["type"], contact.get("res2_part"))
            if first is None or second is None or len(first) == 0 or len(second) == 0:
                continue
            distance = float(distance_array(first.positions, second.positions).min())
            if best[0] is None or distance < best[0]:
                best = (distance, structure)
        return best


def _within_tolerance(contact: Dict, cutoffs: Mapping[str, float], tolerance: Optional[float]) -> bool:
    """True when a distance-only contact is within cutoff + tolerance in the other structure."""
    if tolerance is None or contact["b_distance"] is None:
        return False
    cutoff = cutoffs.get(contact["type"])
    return cutoff is not None and contact["b_distance"] <= cutoff + tolerance


def _msa_solute_key(interaction, positions: StructurePositions, match_type: bool):
    solutes = []
    for endpoint in (interaction.endpoint1, interaction.endpoint2):
        if endpoint.is_water:
            continue
        position = positions(endpoint)
        if position is None:
            return None
        solutes.append((position, endpoint.part, endpoint.kind.value))
    solutes = tuple(sorted(solutes, key=lambda item: (position_order(item[0]), item[1], item[2])))
    if match_type:
        return (solutes, interaction.interaction_type.value)
    return (solutes, None)


def _water_entries(results, mapper: ResidueMapper, names: List[str], match_type: bool, reference):
    entries = []
    for structure in names:
        waters = [
            interaction for interaction in results[structure].interactions
            if interaction.endpoint1.is_water or interaction.endpoint2.is_water
        ]
        if not waters:
            continue
        positions = StructurePositions(
            results[structure].interactions, _column_of(mapper, structure)
        )
        rotation, translation = _aligned_frame_transform(results, mapper, reference, structure)
        for interaction in waters:
            entries.append((
                interaction,
                rotation,
                translation,
                _msa_solute_key(interaction, positions, match_type),
            ))
    return entries
