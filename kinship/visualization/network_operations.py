"""
Network operations for KINSHIP.

Provides set-like operations on interaction networks:
- Subtraction: Find contacts in A but not in B
- Addition/Union: Combine contacts from multiple networks
- Intersection: Find contacts common to all networks
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple, Union

from pathlib import Path

import numpy as np

from kinship.contacts.constants import SITE_CUTOFF
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.core.interaction import Interaction


@dataclass
class NetworkOperationResult:
    """
    Result of a network operation.
    
    Attributes:
        contacts: List of contact dicts with res1, res2, type, source info.
        operation: Description of the operation performed.
        source_networks: Names of input networks.
    """
    contacts: List[Dict]
    operation: str
    source_networks: List[str]
    
    @property
    def n_contacts(self) -> int:
        return len(self.contacts)
    
    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        import pandas as pd
        return pd.DataFrame(self.contacts)
    
    def to_contact_list(self) -> List[Tuple[int, int, str]]:
        """Convert to simple (res1, res2, type) tuples."""
        return [(c['res1'], c['res2'], c['type']) for c in self.contacts]

    def visualize(self, output_path: str, *, color_by_type: bool = True) -> None:
        """Write dashes for these contacts. Load the structure the residue numbers belong to.

        Protein anchors are CA, nucleic acids C4', and waters O*. A name and
        chain on the contact are included in the selection. MSA differences
        use the residue numbers from the structure that was subtracted from.
        The script is written to ``output_path`` as given.
        """
        from kinship.visualization.pymol_export import export_interactions_to_pymol

        export_interactions_to_pymol(
            [_interaction_from_contact(contact) for contact in self.contacts],
            output_path,
            color_by_type=color_by_type,
        )
    
    def summary(self) -> str:
        """Generate a text summary."""
        lines = [
            f"Network Operation: {self.operation}",
            f"Source networks: {', '.join(self.source_networks)}",
            f"Resulting contacts: {self.n_contacts}",
        ]
        
        # Type breakdown
        type_counts = {}
        for c in self.contacts:
            t = c.get('type', 'unknown')
            type_counts[t] = type_counts.get(t, 0) + 1
        
        if type_counts:
            lines.append("By type:")
            for t, count in sorted(type_counts.items(), key=lambda x: -x[1]):
                lines.append(f"  - {t}: {count}")
        
        return "\n".join(lines)


def _endpoint_from_side(contact: Dict, index: int) -> Endpoint:
    number = contact[f"res{index}"]
    name = str(contact.get(f"res{index}_name") or "")
    chain = str(contact.get(f"res{index}_chain") or "")
    if name:
        return Endpoint.from_residue(name, number, chain=chain)
    return Endpoint(MoleculeKind.PROTEIN, "", number, chain)


def _interaction_from_contact(contact: Dict) -> Interaction:
    try:
        interaction_type = InteractionType.from_string(str(contact.get("type", "vdw")))
    except ValueError:
        interaction_type = InteractionType.VDW
    return Interaction(
        _endpoint_from_side(contact, 1),
        _endpoint_from_side(contact, 2),
        interaction_type,
    )


def _is_interaction(value) -> bool:
    return isinstance(value, Interaction)


def _interactions_of(network) -> Optional[List[Interaction]]:
    """Interactions from a result, a KIN/KIF/WatCon network, or a list of them."""
    if isinstance(network, ContactResult) or hasattr(network, "interactions"):
        return list(network.interactions)
    if isinstance(network, (list, tuple)) and network and _is_interaction(network[0]):
        return list(network)
    return None


def _is_tuple_operand(network) -> bool:
    return isinstance(network, (list, tuple)) and (not network or isinstance(network[0], tuple))


def _operands(network) -> List:
    """Expand a list of networks. A contact list stays one operand."""
    if (
        isinstance(network, list)
        and network
        and not _is_interaction(network[0])
        and not isinstance(network[0], tuple)
    ):
        return list(network)
    return [network]


def _identity_mode(*networks) -> bool:
    """Match full endpoint identity unless a residue-number tuple list is involved."""
    saw_tuples = False
    for network in networks:
        for item in _operands(network):
            if _is_tuple_operand(item):
                saw_tuples = True
            elif _interactions_of(item) is None and item not in ([], ()):
                raise TypeError(
                    "Expected a ContactResult, KINNetwork, KIFNetwork, WatConNetwork, "
                    "a list of interactions, or a list of (res1, res2, type) tuples."
                )
    return not saw_tuples


def _match_key(interaction: Interaction, match_type: bool):
    key = interaction.key
    if match_type:
        return key
    return (key.endpoint1, key.endpoint2, key.part1, key.part2)


def _number_key(interaction: Interaction, match_type: bool) -> Tuple:
    res1 = min(interaction.endpoint1.number, interaction.endpoint2.number)
    res2 = max(interaction.endpoint1.number, interaction.endpoint2.number)
    if match_type:
        return (res1, res2, interaction.interaction_type.to_string())
    return (res1, res2)


def _ordered_endpoints(interaction: Interaction):
    first, second = interaction.endpoint1, interaction.endpoint2
    if repr((first.identity, first.part)) > repr((second.identity, second.part)):
        return second, first
    return first, second


def _record_from_interaction(interaction: Interaction, *, identity: bool) -> Dict:
    if not identity:
        res1 = min(interaction.endpoint1.number, interaction.endpoint2.number)
        res2 = max(interaction.endpoint1.number, interaction.endpoint2.number)
        return {"res1": res1, "res2": res2, "type": interaction.interaction_type.to_string()}
    first, second = _ordered_endpoints(interaction)
    return {
        "res1": first.number,
        "res2": second.number,
        "res1_name": first.name,
        "res2_name": second.name,
        "res1_chain": first.chain,
        "res2_chain": second.chain,
        "type": interaction.interaction_type.to_string(),
    }


def _load(network, match_type: bool, *, identity: bool) -> Tuple[Set, Dict]:
    """Set of match keys and one output record per key."""
    if isinstance(network, list) and network and _operands(network) != [network]:
        keys: Set = set()
        records: Dict = {}
        for item in network:
            item_keys, item_records = _load(item, match_type, identity=identity)
            keys |= item_keys
            for key, record in item_records.items():
                records.setdefault(key, record)
        return keys, records

    interactions = _interactions_of(network)
    if interactions is not None:
        records = {}
        for interaction in interactions:
            key = _match_key(interaction, match_type) if identity else _number_key(interaction, match_type)
            records.setdefault(key, _record_from_interaction(interaction, identity=identity))
        return set(records), records

    if not isinstance(network, (list, tuple)):
        raise TypeError(
            "Expected a ContactResult, KINNetwork, KIFNetwork, WatConNetwork, "
            "a list of interactions, or a list of (res1, res2, type) tuples."
        )
    records = {}
    for contact in network:
        res1 = min(contact[0], contact[1])
        res2 = max(contact[0], contact[1])
        if match_type and len(contact) > 2:
            key = (res1, res2, contact[2])
            record = {"res1": res1, "res2": res2, "type": contact[2]}
        else:
            key = (res1, res2)
            record = {"res1": res1, "res2": res2, "type": "unknown"}
        records.setdefault(key, record)
    return set(records), records


def _contacts(keys: Set, records: Dict, source: str = "") -> List[Dict]:
    contacts = []
    for key in keys:
        contact = dict(records[key])
        if source:
            contact["source"] = source
        contacts.append(contact)
    contacts.sort(key=lambda item: (
        str(item.get("res1_name", "")),
        item["res1"],
        str(item.get("res2_name", "")),
        item["res2"],
        item.get("type", ""),
    ))
    return contacts


def _interaction_has_water(interaction: Interaction) -> bool:
    return interaction.endpoint1.is_water or interaction.endpoint2.is_water


def _water_coordinate(endpoint: Endpoint) -> Optional[np.ndarray]:
    if not endpoint.is_water:
        return None
    raw = endpoint.coordinate
    if raw is None:
        info = endpoint.attributes or {}
        raw = info.get("coordinate", info.get("center", info.get("coordinates")))
    if raw is None:
        return None
    return np.asarray(raw, dtype=float)


def _placed_water(endpoint: Endpoint, rotation, translation) -> Optional[np.ndarray]:
    coordinate = _water_coordinate(endpoint)
    if coordinate is None:
        return None
    if rotation is not None:
        coordinate = coordinate @ np.asarray(rotation, dtype=float)
    if translation is not None:
        coordinate = coordinate + np.asarray(translation, dtype=float)
    return coordinate


def _topology_path(source: Optional[str]) -> Optional[str]:
    """A file with coordinates for ``source``.

    That is ``source`` itself, or, for a topology without coordinates
    (prmtop, psf, ...), the prepped PDB or PQR that contact analysis wrote
    beside it when it assigned chains. None when neither exists.
    """
    if not source or not Path(source).is_file():
        return None
    from kinship.preparation.prep_topology import prepped_pdb_path, prepped_pqr_path

    for path in (str(source), prepped_pdb_path(str(source)), prepped_pqr_path(str(source))):
        if Path(path).is_file() and _has_coordinates(path, Path(path).stat().st_mtime):
            return path
    return None


@lru_cache(maxsize=64)
def _has_coordinates(path: str, _mtime: float) -> bool:
    from MDAnalysis import Universe

    try:
        Universe(path).atoms.positions
    except Exception:
        return False
    return True


def _frame_transform(reference: Optional[str], mobile: Optional[str]):
    """Rotation and translation that place ``mobile`` coordinates in ``reference``."""
    reference = _topology_path(reference)
    mobile = _topology_path(mobile)
    if reference is None or mobile is None or reference == mobile:
        return None, None
    from kinship.alignment.structural import superposition_transform

    return superposition_transform(reference, mobile)


def _framed_interactions(network):
    """Yield ``(interactions, topology)`` without mixing coordinate frames."""
    if isinstance(network, list) and network and _operands(network) != [network]:
        for item in network:
            yield from _framed_interactions(item)
        return
    results = getattr(network, "results", None)
    if results:
        for result in results.values():
            yield list(result.interactions), result.source_file or None
        return
    interactions = _interactions_of(network)
    if interactions is None:
        return
    yield list(interactions), getattr(network, "source_file", None)


def _networks_have_water(*networks) -> bool:
    for network in networks:
        if _is_tuple_operand(network):
            return False
        for interactions, _source in _framed_interactions(network):
            if any(_interaction_has_water(interaction) for interaction in interactions):
                return True
    return False


def _reference_topology(*networks) -> Optional[str]:
    for network in networks:
        for _interactions, source in _framed_interactions(network):
            path = _topology_path(source)
            if path:
                return path
    return None


def _solute_key(interaction: Interaction, match_type: bool):
    solutes = tuple(sorted(
        (
            (endpoint.identity, endpoint.part)
            for endpoint in (interaction.endpoint1, interaction.endpoint2)
            if not endpoint.is_water
        ),
        key=repr,
    ))
    if match_type:
        return (solutes, interaction.interaction_type.value)
    return (solutes, None)


def _waters_align(left, right, site_cutoff: float) -> bool:
    """True when every water sits within ``site_cutoff`` of a distinct partner water."""
    left_waters = [
        _placed_water(endpoint, left[1], left[2])
        for endpoint in (left[0].endpoint1, left[0].endpoint2)
        if endpoint.is_water
    ]
    right_waters = [
        _placed_water(endpoint, right[1], right[2])
        for endpoint in (right[0].endpoint1, right[0].endpoint2)
        if endpoint.is_water
    ]
    if len(left_waters) != len(right_waters) or any(item is None for item in left_waters + right_waters):
        return False
    unused = list(right_waters)
    for coordinate in left_waters:
        distances = [float(np.linalg.norm(coordinate - other)) for other in unused]
        nearest = int(np.argmin(distances))
        if distances[nearest] > site_cutoff:
            return False
        unused.pop(nearest)
    return True


def _entries_match(left, right, site_cutoff: float) -> bool:
    if left[3] is None or right[3] is None or left[3] != right[3]:
        return False
    return _waters_align(left, right, site_cutoff)


def spatial_water_difference(side_a, side_b, site_cutoff: float = SITE_CUTOFF):
    """Contacts from ``side_a`` with no spatially equivalent water contact in ``side_b``.

    Each entry is ``(interaction, rotation, translation, solute_key)``. The
    solute key is the non-water endpoints. Waters match by coordinate after
    ``rotation`` and ``translation``, so a cluster center and an individual
    water within ``site_cutoff`` are the same contact.
    """
    kept = []
    for entry in side_a:
        if entry[3] is not None and any(_entries_match(entry, other, site_cutoff) for other in side_b):
            continue
        if entry[3] is not None and any(_entries_match(entry, earlier, site_cutoff) for earlier in kept):
            continue
        kept.append(entry)
    return kept


def _spatial_entries(network, match_type: bool, reference: Optional[str], solute_key):
    entries = []
    for interactions, source in _framed_interactions(network):
        rotation, translation = _frame_transform(reference, source)
        for interaction in interactions:
            if not _interaction_has_water(interaction):
                continue
            entries.append((
                interaction,
                rotation,
                translation,
                solute_key(interaction, match_type),
            ))
    return entries


def _nonwater_interactions(network) -> List[Interaction]:
    collected = []
    for interactions, _source in _framed_interactions(network):
        collected.extend(
            interaction for interaction in interactions if not _interaction_has_water(interaction)
        )
    return collected


def _records_for(interactions, *, identity: bool, source: str = "") -> List[Dict]:
    records = {}
    for interaction in interactions:
        key = _match_key(interaction, True) if identity else _number_key(interaction, True)
        records.setdefault(key, _record_from_interaction(interaction, identity=identity))
    return _contacts(set(records), records, source=source)


def subtract_networks(
    network_a: Union[ContactResult, List[Tuple[int, int, str]]],
    network_b: Union[ContactResult, List[Tuple[int, int, str]], List],
    name_a: str = "A",
    name_b: str = "B",
    match_type: bool = True,
    site_cutoff: float = SITE_CUTOFF,
) -> NetworkOperationResult:
    """
    Find contacts in network A that are NOT in network B.
    
    This is the set difference: A - B
    
    Args:
        network_a: ContactResult, KINNetwork, KIFNetwork, WatConNetwork,
            a list of interactions, or a list of (res1, res2, type) tuples.
        network_b: Network to subtract, or a list of networks to subtract.
        name_a: Name for network A (for reporting).
        name_b: Name for network B (for reporting).
        match_type: If True, contacts must match by interaction type too.
            Networks match on endpoint identity (name, number, chain, and part).
            Tuple lists match on residue number.
        site_cutoff: Distance in Å at which a water cluster and an individual
            water are the same contact. Protein endpoints still match by
            identity. When both structures have topology files, the second
            is superimposed on the first before the coordinates are compared.
    
    Returns:
        NetworkOperationResult with contacts in A but not in B.
    
    Example:
        >>> # Find contacts unique to protein A (not in B)
        >>> unique_to_a = subtract_networks(result_a, result_b)
        >>> 
        >>> # Find contacts in A but not in B or C
        >>> unique_to_a = subtract_networks(result_a, [result_b, result_c])
        >>> unique_to_kin = subtract_networks(kin_network, watcon_network)
    """
    identity = _identity_mode(network_a, network_b)
    if isinstance(network_b, list) and _operands(network_b) != [network_b]:
        name_b = f"[{len(network_b)} networks]"
    if identity and _networks_have_water(network_a, network_b):
        contacts = _subtract_with_waters(
            network_a, network_b, match_type, identity, site_cutoff, name_a,
        )
    else:
        set_a, records_a = _load(network_a, match_type, identity=identity)
        set_b, _records_b = _load(network_b, match_type, identity=identity)
        contacts = _contacts(set_a - set_b, records_a, source=name_a)
    
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"{name_a} - {name_b}",
        source_networks=[name_a, name_b],
    )


def _subtract_with_waters(network_a, network_b, match_type, identity, site_cutoff, source) -> List[Dict]:
    reference = _reference_topology(network_a, network_b)
    nonwater_a = _nonwater_interactions(network_a)
    nonwater_b = _nonwater_interactions(network_b)
    if nonwater_a:
        set_a, records_a = _load(nonwater_a, match_type, identity=identity)
        set_b = _load(nonwater_b, match_type, identity=identity)[0] if nonwater_b else set()
        contacts = _contacts(set_a - set_b, records_a, source=source)
    else:
        contacts = []
    kept = spatial_water_difference(
        _spatial_entries(network_a, match_type, reference, _solute_key),
        _spatial_entries(network_b, match_type, reference, _solute_key),
        site_cutoff,
    )
    contacts.extend(_records_for((entry[0] for entry in kept), identity=identity, source=source))
    return contacts


def add_networks(
    *networks: Union[ContactResult, List[Tuple[int, int, str]]],
    names: Optional[List[str]] = None,
    match_type: bool = True,
) -> NetworkOperationResult:
    """
    Combine contacts from multiple networks (union).
    
    Args:
        *networks: Networks to combine.
        names: Names for the networks (for reporting).
        match_type: If True, contacts are distinguished by type.
    
    Returns:
        NetworkOperationResult with all unique contacts.
    
    Example:
        >>> # Combine contacts from A and B
        >>> combined = add_networks(result_a, result_b, names=["A", "B"])
    """
    if not networks:
        return NetworkOperationResult(
            contacts=[],
            operation="union()",
            source_networks=[],
        )
    
    if names is None:
        names = [f"net{i}" for i in range(len(networks))]
    
    identity = _identity_mode(*networks)
    combined = set()
    records = {}
    for network in networks:
        keys, found = _load(network, match_type, identity=identity)
        combined |= keys
        for key, record in found.items():
            records.setdefault(key, record)
    contacts = _contacts(combined, records)
    
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"union({', '.join(names)})",
        source_networks=list(names),
    )


def intersect_networks(
    *networks: Union[ContactResult, List[Tuple[int, int, str]]],
    names: Optional[List[str]] = None,
    match_type: bool = True,
) -> NetworkOperationResult:
    """
    Find contacts common to ALL networks (intersection).
    
    Args:
        *networks: Networks to intersect.
        names: Names for the networks (for reporting).
        match_type: If True, contacts must match by type.
    
    Returns:
        NetworkOperationResult with contacts present in all networks.
    
    Example:
        >>> # Find contacts common to A, B, and C
        >>> common = intersect_networks(result_a, result_b, result_c)
    """
    if not networks:
        return NetworkOperationResult(
            contacts=[],
            operation="intersection()",
            source_networks=[],
        )
    
    if names is None:
        names = [f"net{i}" for i in range(len(networks))]
    
    identity = _identity_mode(*networks)
    result, records = _load(networks[0], match_type, identity=identity)
    for network in networks[1:]:
        keys, _found = _load(network, match_type, identity=identity)
        result &= keys
    contacts = _contacts(result, records)
    
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"intersection({', '.join(names)})",
        source_networks=list(names),
    )


def symmetric_difference(
    network_a: Union[ContactResult, List[Tuple[int, int, str]]],
    network_b: Union[ContactResult, List[Tuple[int, int, str]]],
    name_a: str = "A",
    name_b: str = "B",
    match_type: bool = True,
    site_cutoff: float = SITE_CUTOFF,
) -> NetworkOperationResult:
    """
    Find contacts that are in A or B but not in both (symmetric difference).
    
    This is (A - B) ∪ (B - A), i.e., contacts unique to either network.
    
    Args:
        network_a: First network.
        network_b: Second network.
        name_a: Name for network A.
        name_b: Name for network B.
        match_type: If True, contacts are distinguished by type.
    
    Returns:
        NetworkOperationResult with contacts unique to either network.
    """
    identity = _identity_mode(network_a, network_b)
    if identity and _networks_have_water(network_a, network_b):
        contacts = _symmetric_with_waters(
            network_a, network_b, match_type, identity, site_cutoff, name_a, name_b,
        )
        return NetworkOperationResult(
            contacts=contacts,
            operation=f"{name_a} ⊕ {name_b} (symmetric difference)",
            source_networks=[name_a, name_b],
        )
    set_a, records_a = _load(network_a, match_type, identity=identity)
    set_b, records_b = _load(network_b, match_type, identity=identity)
    records = {**records_b, **records_a}
    labeled = {}
    for key in set_a ^ set_b:
        contact = dict(records[key])
        contact["source"] = name_a if key in set_a else name_b
        labeled[key] = contact
    contacts = _contacts(set_a ^ set_b, labeled)
    
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"{name_a} ⊕ {name_b} (symmetric difference)",
        source_networks=[name_a, name_b],
    )


def _symmetric_with_waters(
    network_a, network_b, match_type, identity, site_cutoff, name_a, name_b,
) -> List[Dict]:
    reference = _reference_topology(network_a, network_b)
    nonwater_a = _nonwater_interactions(network_a)
    nonwater_b = _nonwater_interactions(network_b)
    set_a, records_a = _load(nonwater_a, match_type, identity=identity) if nonwater_a else (set(), {})
    set_b, records_b = _load(nonwater_b, match_type, identity=identity) if nonwater_b else (set(), {})
    records = {**records_b, **records_a}
    labeled = {}
    for key in set_a ^ set_b:
        contact = dict(records[key])
        contact["source"] = name_a if key in set_a else name_b
        labeled[key] = contact
    contacts = _contacts(set_a ^ set_b, labeled)
    entries_a = _spatial_entries(network_a, match_type, reference, _solute_key)
    entries_b = _spatial_entries(network_b, match_type, reference, _solute_key)
    contacts.extend(_records_for(
        (entry[0] for entry in spatial_water_difference(entries_a, entries_b, site_cutoff)),
        identity=identity,
        source=name_a,
    ))
    contacts.extend(_records_for(
        (entry[0] for entry in spatial_water_difference(entries_b, entries_a, site_cutoff)),
        identity=identity,
        source=name_b,
    ))
    return contacts


def filter_by_type(
    network: Union[ContactResult, List[Dict], NetworkOperationResult],
    interaction_types: List[str],
    exclude: bool = False,
) -> NetworkOperationResult:
    """
    Filter a network to include/exclude specific interaction types.
    
    Args:
        network: Network to filter.
        interaction_types: List of interaction types (e.g., ['hbond', 'salt_bridge']).
        exclude: If True, exclude these types instead of including.
    
    Returns:
        Filtered NetworkOperationResult.
    """
    # Normalize type names
    types_set = {t.lower() for t in interaction_types}
    
    if isinstance(network, NetworkOperationResult):
        contacts = network.contacts
    elif _interactions_of(network) is not None:
        _keys, records = _load(network, True, identity=True)
        contacts = list(records.values())
    else:
        contacts = network
    
    # Filter
    filtered = []
    for c in contacts:
        c_type = c.get('type', 'unknown').lower()
        in_types = c_type in types_set
        
        if exclude:
            if not in_types:
                filtered.append(c)
        else:
            if in_types:
                filtered.append(c)
    
    type_str = ', '.join(interaction_types)
    op = f"exclude({type_str})" if exclude else f"filter({type_str})"
    
    return NetworkOperationResult(
        contacts=filtered,
        operation=op,
        source_networks=[],
    )
