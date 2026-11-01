"""
Residue mapping module for KINSHIP.

Provides tools to map residue positions and contacts between
aligned protein structures.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union
import re

from kinship.alignment.msa import MultipleSequenceAlignment
from kinship.alignment.sequence_utils import THREE_TO_ONE


@dataclass
class MappedContact:
    """
    A contact mapped from one structure to another.
    
    Attributes:
        source_res1: (resname, resid) in source structure.
        source_res2: (resname, resid) in source structure.
        target_res1: (resname, resid) in target structure.
        target_res2: (resname, resid) in target structure.
        interaction_type: Type of interaction.
        mapping_quality: Quality of the mapping ("exact", "msa", "structural").
    """
    source_res1: Tuple[str, int]
    source_res2: Tuple[str, int]
    target_res1: Optional[Tuple[str, int]]
    target_res2: Optional[Tuple[str, int]]
    interaction_type: str
    mapping_quality: str = "msa"
    
    @property
    def is_mapped(self) -> bool:
        """True if both residues could be mapped."""
        return self.target_res1 is not None and self.target_res2 is not None
    
    def to_label(self, use_target: bool = True) -> str:
        """Generate a contact label."""
        if use_target and self.is_mapped:
            r1_name, r1_num = self.target_res1
            r2_name, r2_num = self.target_res2
        else:
            r1_name, r1_num = self.source_res1
            r2_name, r2_num = self.source_res2
        
        return f"{r1_num}{r1_name}-{r2_num}{r2_name}_{self.interaction_type}"


class ResidueMapper:
    """
    Map residues and contacts between aligned structures.
    
    Provides functionality to:
    - Map individual residues between structures using MSA
    - Map entire contact networks
    - Identify shared contacts across multiple structures
    
    Example:
        >>> mapper = ResidueMapper(msa, reference="structure1")
        >>> mapped_resid = mapper.map_residue("structure2", 42)
        >>> mapped_contacts = mapper.map_contacts(contact_result, "structure2")
    """
    
    def __init__(
        self,
        msa: MultipleSequenceAlignment,
        reference: Optional[str] = None,
        pdb_residue_mappings: Optional[Dict[str, Dict[int, Tuple[str, int]]]] = None,
    ):
        """
        Initialize residue mapper.
        
        Args:
            msa: Multiple sequence alignment.
            reference: Name of reference sequence (default: first sequence).
            pdb_residue_mappings: Optional dict mapping structure names to
                                 their sequence-to-PDB residue mappings.
        """
        self.msa = msa
        self.reference = reference or msa.names[0]
        self.pdb_residue_mappings = pdb_residue_mappings or {}
        
        # Sequence index -> MSA column, and the reverse. PDB residue numbers
        # are converted to sequence indices when a residue map is available.
        self._pdb_to_msa = {}
        self._msa_to_pdb = {}
        self._pdb_number_to_sequence = {}
        
        for name in msa.names:
            self._pdb_to_msa[name] = msa.get_pdb_to_msa_mapping(name)
            self._msa_to_pdb[name] = msa.get_msa_to_pdb_mapping(name)
            residue_map = self.pdb_residue_mappings.get(name)
            if residue_map:
                self._pdb_number_to_sequence[name] = {
                    int(pdb_resid): int(seq_index)
                    for seq_index, (_resname, pdb_resid) in residue_map.items()
                }
    
    def map_residue(
        self,
        source: str,
        target: str,
        residue_num: int,
    ) -> Optional[int]:
        """
        Map a residue from source structure to target structure.
        
        Args:
            source: Name of source structure.
            target: Name of target structure.
            residue_num: Residue number in source structure.
        
        Returns:
            Corresponding residue number in target, or None if gap.
        """
        msa_col = self._msa_column(source, residue_num)
        if msa_col is None:
            return None
        return self._number_from_column(target, msa_col)
    
    def map_residue_to_all(
        self,
        source: str,
        residue_num: int,
    ) -> Dict[str, Optional[int]]:
        """
        Map a residue from source to all other structures.
        
        Args:
            source: Name of source structure.
            residue_num: Residue number in source structure.
        
        Returns:
            Dict mapping structure names to residue numbers (or None).
        """
        result = {}
        msa_col = self._msa_column(source, residue_num)
        
        for name in self.msa.names:
            if name == source:
                result[name] = residue_num
            elif msa_col is not None:
                result[name] = self._number_from_column(name, msa_col)
            else:
                result[name] = None
        
        return result
    
    def map_contact(
        self,
        source: str,
        target: str,
        res1_num: int,
        res2_num: int,
        res1_name: str = "",
        res2_name: str = "",
        interaction_type: str = "unknown",
    ) -> MappedContact:
        """
        Map a single contact from source to target structure.
        
        Args:
            source: Name of source structure.
            target: Name of target structure.
            res1_num: First residue number.
            res2_num: Second residue number.
            res1_name: First residue name.
            res2_name: Second residue name.
            interaction_type: Type of interaction.
        
        Returns:
            MappedContact object.
        """
        target_res1 = self.map_residue(source, target, res1_num)
        target_res2 = self.map_residue(source, target, res2_num)
        
        # Try to get residue names for target
        target_res1_tuple = None
        target_res2_tuple = None
        
        if target_res1 is not None:
            target_name1 = self._get_residue_name(target, target_res1)
            target_res1_tuple = (target_name1, target_res1)
        
        if target_res2 is not None:
            target_name2 = self._get_residue_name(target, target_res2)
            target_res2_tuple = (target_name2, target_res2)
        
        return MappedContact(
            source_res1=(res1_name, res1_num),
            source_res2=(res2_name, res2_num),
            target_res1=target_res1_tuple,
            target_res2=target_res2_tuple,
            interaction_type=interaction_type,
        )
    
    def column(self, structure: str, residue_num: int) -> Optional[int]:
        """MSA column for a residue number, or None if it is not aligned."""
        return self._msa_column(structure, residue_num)

    def residue_at(self, structure: str, msa_col: int) -> Optional[int]:
        """Residue number at an MSA column, or None at a gap."""
        return self._number_from_column(structure, msa_col)

    def residue_name(self, structure: str, residue_num: int) -> str:
        """Three-letter residue name at a residue number."""
        return self._get_residue_name(structure, residue_num)

    def column_map(self, structure: str) -> Dict[int, int]:
        """Residue number to MSA column for every aligned residue.

        Keys are PDB residue numbers when a residue map is available, so a
        shifted numbering scheme still matches. Otherwise they are ungapped
        sequence positions.
        """
        sequence_to_column = self._pdb_to_msa[structure]
        residue_map = self.pdb_residue_mappings.get(structure)
        if not residue_map:
            return dict(sequence_to_column)
        columns = {}
        for sequence_index, (_resname, pdb_resid) in residue_map.items():
            column = sequence_to_column.get(int(sequence_index))
            if column is not None:
                columns[int(pdb_resid)] = column
        return columns

    def _sequence_index(self, structure: str, residue_num: int) -> Optional[int]:
        """Sequence position for a residue number.

        Without a PDB map, the residue number is already that position.
        """
        by_number = self._pdb_number_to_sequence.get(structure)
        if not by_number:
            return int(residue_num)
        return by_number.get(int(residue_num))

    def _msa_column(self, structure: str, residue_num: int) -> Optional[int]:
        """MSA column for a PDB residue number."""
        sequence_index = self._sequence_index(structure, residue_num)
        if sequence_index is None:
            return None
        return self._pdb_to_msa[structure].get(sequence_index)

    def _number_from_column(self, structure: str, msa_col: int) -> Optional[int]:
        """PDB residue number, or sequence position when no PDB map exists."""
        sequence_index = self._msa_to_pdb[structure].get(msa_col)
        if sequence_index is None:
            return None
        residue_map = self.pdb_residue_mappings.get(structure)
        if residue_map and sequence_index in residue_map:
            return int(residue_map[sequence_index][1])
        return sequence_index

    def _get_residue_name(self, structure: str, residue_num: int) -> str:
        """Get residue name at a residue number."""
        sequence_index = self._sequence_index(structure, residue_num)
        if structure in self.pdb_residue_mappings:
            mapping = self.pdb_residue_mappings[structure]
            if sequence_index in mapping:
                return mapping[sequence_index][0]
        
        # Otherwise, use the MSA sequence
        seq = self.msa.get_sequence(structure, with_gaps=False)
        if sequence_index is not None and 1 <= sequence_index <= len(seq):
            one_letter = seq[sequence_index - 1]
            from kinship.alignment.sequence_utils import ONE_TO_THREE
            return ONE_TO_THREE.get(one_letter, "UNK")
        
        return "UNK"
    
    def map_contacts_to_reference(
        self,
        source: str,
        contacts: List[Tuple[int, int, str, str, str]],
    ) -> List[MappedContact]:
        """
        Map contacts from source structure to reference.
        
        Args:
            source: Name of source structure.
            contacts: List of (res1_num, res2_num, res1_name, res2_name, type) tuples.
        
        Returns:
            List of MappedContact objects.
        """
        mapped = []
        for res1_num, res2_num, res1_name, res2_name, int_type in contacts:
            mc = self.map_contact(
                source, self.reference,
                res1_num, res2_num, res1_name, res2_name, int_type
            )
            mapped.append(mc)
        return mapped
    
    def find_shared_contacts(
        self,
        contacts_by_structure: Dict[str, List[Tuple[int, int, str]]],
        min_structures: int = 2,
    ) -> Dict[Tuple[int, int], Dict[str, any]]:
        """
        Find contacts shared across multiple structures.
        
        Maps all contacts to MSA coordinates and identifies those
        present in multiple structures.
        
        Args:
            contacts_by_structure: Dict mapping structure names to
                                   list of (res1, res2, type) tuples.
            min_structures: Minimum structures for a contact to be "shared".
        
        Returns:
            Dict mapping MSA contact (msa_res1, msa_res2) to info about
            which structures have it and interaction types.
        """
        # Map all contacts to MSA coordinates
        msa_contacts: Dict[Tuple[int, int], Dict] = {}
        
        for structure, contacts in contacts_by_structure.items():
            for res1, res2, int_type in contacts:
                # Map PDB residue numbers through the sequence to MSA columns.
                msa_res1 = self._msa_column(structure, res1)
                msa_res2 = self._msa_column(structure, res2)
                
                if msa_res1 is None or msa_res2 is None:
                    continue
                
                # Normalize order
                msa_key = (min(msa_res1, msa_res2), max(msa_res1, msa_res2))
                
                if msa_key not in msa_contacts:
                    msa_contacts[msa_key] = {
                        'structures': set(),
                        'types': {},
                        'pdb_positions': {},
                    }
                
                msa_contacts[msa_key]['structures'].add(structure)
                msa_contacts[msa_key]['types'][structure] = int_type
                msa_contacts[msa_key]['pdb_positions'][structure] = (res1, res2)
        
        # Filter to shared contacts
        shared = {
            key: info for key, info in msa_contacts.items()
            if len(info['structures']) >= min_structures
        }
        
        return shared
    
    def get_conservation_score(
        self,
        shared_contacts: Dict[Tuple[int, int], Dict],
        n_structures: int,
    ) -> Dict[Tuple[int, int], float]:
        """
        Calculate conservation score for each shared contact.
        
        Args:
            shared_contacts: Output from find_shared_contacts.
            n_structures: Total number of structures.
        
        Returns:
            Dict mapping MSA contact to conservation score (0-1).
        """
        scores = {}
        for msa_key, info in shared_contacts.items():
            score = len(info['structures']) / n_structures
            scores[msa_key] = score
        return scores
    
    def project_contacts_to_structure(
        self,
        shared_contacts: Dict[Tuple[int, int], Dict],
        target_structure: str,
    ) -> List[Dict]:
        """
        Project shared contacts onto a target structure.
        
        Args:
            shared_contacts: Output from find_shared_contacts.
            target_structure: Name of target structure for projection.
        
        Returns:
            List of contact dicts with PDB coordinates for target.
        """
        projected = []
        
        for (msa_res1, msa_res2), info in shared_contacts.items():
            # Map MSA to target PDB
            pdb_res1 = self._msa_to_pdb[target_structure].get(msa_res1)
            pdb_res2 = self._msa_to_pdb[target_structure].get(msa_res2)
            
            if pdb_res1 is None or pdb_res2 is None:
                continue  # Gap in target structure
            
            # Determine most common interaction type
            type_counts = {}
            for struct, int_type in info['types'].items():
                type_counts[int_type] = type_counts.get(int_type, 0) + 1
            most_common_type = max(type_counts, key=type_counts.get)
            
            projected.append({
                'res1': pdb_res1,
                'res2': pdb_res2,
                'res1_name': self._get_residue_name(target_structure, pdb_res1),
                'res2_name': self._get_residue_name(target_structure, pdb_res2),
                'type': most_common_type,
                'conservation': len(info['structures']),
                'structures': list(info['structures']),
                'msa_positions': (msa_res1, msa_res2),
            })
        
        return projected
