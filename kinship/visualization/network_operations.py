"""
Network operations for KINSHIP.

Provides set-like operations on interaction networks:
- Subtraction: Find contacts in A but not in B
- Addition/Union: Combine contacts from multiple networks
- Intersection: Find contacts common to all networks
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType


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


def _contact_result_to_set(
    result: ContactResult,
    include_type: bool = True,
) -> Set[Tuple]:
    """
    Convert ContactResult interactions to a set for set operations.
    
    Args:
        result: ContactResult object.
        include_type: If True, tuples include interaction type.
    
    Returns:
        Set of (res1, res2) or (res1, res2, type) tuples.
    """
    contacts = set()
    for interaction in result.interactions:
        res1 = min(interaction.endpoint1.number, interaction.endpoint2.number)
        res2 = max(interaction.endpoint1.number, interaction.endpoint2.number)
        
        if include_type:
            int_type = interaction.interaction_type.to_string()
            contacts.add((res1, res2, int_type))
        else:
            contacts.add((res1, res2))
    
    return contacts


def _contact_list_to_set(
    contacts: List[Tuple[int, int, str]],
    include_type: bool = True,
) -> Set[Tuple]:
    """Convert a list of contact tuples to a normalized set."""
    result = set()
    for c in contacts:
        res1 = min(c[0], c[1])
        res2 = max(c[0], c[1])
        if include_type and len(c) > 2:
            result.add((res1, res2, c[2]))
        else:
            result.add((res1, res2))
    return result


def _set_to_contact_list(
    contact_set: Set[Tuple],
    source: str = "",
) -> List[Dict]:
    """Convert a set of contact tuples back to contact dicts."""
    contacts = []
    for c in contact_set:
        contact_dict = {
            'res1': c[0],
            'res2': c[1],
        }
        if len(c) > 2:
            contact_dict['type'] = c[2]
        else:
            contact_dict['type'] = 'unknown'
        
        if source:
            contact_dict['source'] = source
        
        contacts.append(contact_dict)
    
    # Sort by residue numbers
    contacts.sort(key=lambda x: (x['res1'], x['res2']))
    return contacts


def subtract_networks(
    network_a: Union[ContactResult, List[Tuple[int, int, str]]],
    network_b: Union[ContactResult, List[Tuple[int, int, str]], List],
    name_a: str = "A",
    name_b: str = "B",
    match_type: bool = True,
) -> NetworkOperationResult:
    """
    Find contacts in network A that are NOT in network B.
    
    This is the set difference: A - B
    
    Args:
        network_a: First network (ContactResult or list of (res1, res2, type) tuples).
        network_b: Second network, or list of networks to subtract.
        name_a: Name for network A (for reporting).
        name_b: Name for network B (for reporting).
        match_type: If True, contacts must match by type too.
                   If False, only residue pairs are compared.
    
    Returns:
        NetworkOperationResult with contacts in A but not in B.
    
    Example:
        >>> # Find contacts unique to protein A (not in B)
        >>> unique_to_a = subtract_networks(result_a, result_b)
        >>> 
        >>> # Find contacts in A but not in B or C
        >>> unique_to_a = subtract_networks(result_a, [result_b, result_c])
    """
    # Convert network A to set
    if isinstance(network_a, ContactResult):
        set_a = _contact_result_to_set(network_a, include_type=match_type)
    else:
        set_a = _contact_list_to_set(network_a, include_type=match_type)
    
    # Convert network B (or list of networks) to set
    if isinstance(network_b, list) and network_b and isinstance(network_b[0], (ContactResult, list)):
        # List of networks to subtract
        set_b = set()
        names_b = []
        for i, net in enumerate(network_b):
            if isinstance(net, ContactResult):
                set_b |= _contact_result_to_set(net, include_type=match_type)
            elif isinstance(net, tuple):
                # Single tuple, convert to list
                set_b |= _contact_list_to_set([net], include_type=match_type)
            else:
                set_b |= _contact_list_to_set(net, include_type=match_type)
        name_b = f"[{len(network_b)} networks]"
    elif isinstance(network_b, ContactResult):
        set_b = _contact_result_to_set(network_b, include_type=match_type)
    else:
        set_b = _contact_list_to_set(network_b, include_type=match_type)
    
    # Perform subtraction
    result_set = set_a - set_b
    
    contacts = _set_to_contact_list(result_set, source=name_a)
    
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"{name_a} - {name_b}",
        source_networks=[name_a, name_b],
    )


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
    
    combined = set()
    for network in networks:
        if isinstance(network, ContactResult):
            combined |= _contact_result_to_set(network, include_type=match_type)
        else:
            combined |= _contact_list_to_set(network, include_type=match_type)
    
    contacts = _set_to_contact_list(combined)
    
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
    
    # Start with first network
    first = networks[0]
    if isinstance(first, ContactResult):
        result = _contact_result_to_set(first, include_type=match_type)
    else:
        result = _contact_list_to_set(first, include_type=match_type)
    
    # Intersect with remaining networks
    for network in networks[1:]:
        if isinstance(network, ContactResult):
            net_set = _contact_result_to_set(network, include_type=match_type)
        else:
            net_set = _contact_list_to_set(network, include_type=match_type)
        result &= net_set
    
    contacts = _set_to_contact_list(result)
    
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
    # Convert to sets
    if isinstance(network_a, ContactResult):
        set_a = _contact_result_to_set(network_a, include_type=match_type)
    else:
        set_a = _contact_list_to_set(network_a, include_type=match_type)
    
    if isinstance(network_b, ContactResult):
        set_b = _contact_result_to_set(network_b, include_type=match_type)
    else:
        set_b = _contact_list_to_set(network_b, include_type=match_type)
    
    # Symmetric difference
    result_set = set_a ^ set_b
    
    contacts = _set_to_contact_list(result_set)
    
    # Add source info
    for contact in contacts:
        key = (contact['res1'], contact['res2'], contact.get('type', 'unknown'))
        if key in set_a and key not in set_b:
            contact['source'] = name_a
        elif key in set_b and key not in set_a:
            contact['source'] = name_b
        else:
            # For non-type matching
            contact['source'] = 'unknown'
    
    return NetworkOperationResult(
        contacts=contacts,
        operation=f"{name_a} ⊕ {name_b} (symmetric difference)",
        source_networks=[name_a, name_b],
    )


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
    
    # Get contacts list
    if isinstance(network, ContactResult):
        contacts = []
        for i in network.interactions:
            contacts.append({
                'res1': i.endpoint1.number,
                'res2': i.endpoint2.number,
                'type': i.interaction_type.to_string(),
            })
    elif isinstance(network, NetworkOperationResult):
        contacts = network.contacts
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
