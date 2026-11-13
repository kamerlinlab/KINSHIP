"""
Residue mapping module for KINSHIP.

Provides tools to map residue positions and contacts between
aligned protein structures.
"""

from typing import Dict, Optional, Tuple

from kinship.alignment.msa import MultipleSequenceAlignment


def _entry_chain(entry) -> Optional[str]:
    """Chain of a residue-map entry, or None when it has none."""
    return (str(entry[2]) or None) if len(entry) > 2 and entry[2] is not None else None


def _index_by_number(structure: str, residue_map) -> Dict[int, Dict[Optional[str], int]]:
    """PDB residue number → {chain: sequence index}; chain None when unknown."""
    by_number: Dict[int, Dict[Optional[str], int]] = {}
    for seq_index, entry in residue_map.items():
        number, chain = int(entry[1]), _entry_chain(entry)
        chains = by_number.setdefault(number, {})
        if chain in chains or (chains and (chain is None or None in chains)):
            where = f" in chain {chain!r}" if chain else ""
            raise ValueError(
                f"Residue {number} appears more than once{where} in the residue map "
                f"of {structure}; give each entry its chain, as "
                "(residue name, residue number, chain)"
            )
        chains[chain] = int(seq_index)
    return by_number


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
                their sequence index (1-based) → (residue name, PDB residue
                number, chain). The chain may be left out, or empty, when
                every residue number appears once; such a residue then
                matches a lookup in any chain.

        Without a residue map, a structure's residue numbers are taken to be
        sequence positions.
        """
        self.msa = msa
        self.reference = reference or msa.names[0]
        self.pdb_residue_mappings = pdb_residue_mappings or {}

        # Sequence index -> MSA column, and the reverse. PDB residue numbers
        # are converted to sequence indices when a residue map is available.
        self._pdb_to_msa = {}
        self._msa_to_pdb = {}
        # PDB residue number -> {chain (None when unknown): sequence index}
        self._pdb_number_to_sequence = {}

        for name in msa.names:
            self._pdb_to_msa[name] = msa.get_pdb_to_msa_mapping(name)
            self._msa_to_pdb[name] = msa.get_msa_to_pdb_mapping(name)
            residue_map = self.pdb_residue_mappings.get(name)
            if residue_map:
                self._pdb_number_to_sequence[name] = _index_by_number(name, residue_map)

    def map_residue(
        self,
        source: str,
        target: str,
        residue_num: int,
        chain: Optional[str] = None,
    ) -> Optional[int]:
        """
        Map a residue from source structure to target structure.

        Args:
            source: Name of source structure.
            target: Name of target structure.
            residue_num: Residue number in source structure.
            chain: Chain of the residue in source. Needed when its number
                appears in more than one aligned chain.

        Returns:
            Corresponding residue number in target, or None if gap.
        """
        msa_col = self._msa_column(source, residue_num, chain)
        if msa_col is None:
            return None
        return self._number_from_column(target, msa_col)

    def column(
        self, structure: str, residue_num: int, chain: Optional[str] = None
    ) -> Optional[int]:
        """MSA column for a residue, or None if it is not aligned.

        ``chain`` is the residue's chain. A residue in a chain that was not
        aligned has no column. Without ``chain``, the number must appear in
        only one aligned chain.
        """
        return self._msa_column(structure, residue_num, chain)

    def residue_at(self, structure: str, msa_col: int) -> Optional[int]:
        """Residue number at an MSA column, or None at a gap."""
        return self._number_from_column(structure, msa_col)

    def chain_at(self, structure: str, msa_col: int) -> Optional[str]:
        """Chain of the residue at an MSA column, or None at a gap or when unknown."""
        sequence_index = self._msa_to_pdb[structure].get(msa_col)
        entry = self.pdb_residue_mappings.get(structure, {}).get(sequence_index)
        return _entry_chain(entry) if entry else None

    def residue_name(
        self, structure: str, residue_num: int, chain: Optional[str] = None
    ) -> str:
        """Three-letter residue name at a residue number."""
        return self._get_residue_name(structure, residue_num, chain)

    def columns_by_residue(self, structure: str) -> Dict[Tuple[Optional[str], int], int]:
        """(chain, residue number) → MSA column for every aligned residue.

        The chain is None when the residue map has none. Without a residue
        map, the numbers are ungapped sequence positions.
        """
        sequence_to_column = self._pdb_to_msa[structure]
        residue_map = self.pdb_residue_mappings.get(structure)
        if not residue_map:
            return {(None, index): column for index, column in sequence_to_column.items()}
        columns = {}
        for sequence_index, entry in residue_map.items():
            column = sequence_to_column.get(int(sequence_index))
            if column is not None:
                columns[(_entry_chain(entry), int(entry[1]))] = column
        return columns

    def _sequence_index(
        self, structure: str, residue_num: int, chain: Optional[str] = None
    ) -> Optional[int]:
        """Sequence position for a residue number in ``chain``.

        Without a PDB map, the residue number is already that position.
        """
        by_number = self._pdb_number_to_sequence.get(structure)
        if not by_number:
            return int(residue_num)
        by_chain = by_number.get(int(residue_num))
        if not by_chain:
            return None
        if chain:
            if chain in by_chain:
                return by_chain[chain]
            # A residue map without chains matches any chain.
            return by_chain.get(None)
        if len(by_chain) == 1:
            return next(iter(by_chain.values()))
        raise ValueError(
            f"Residue {residue_num} of {structure} is in aligned chains "
            f"{sorted(by_chain)}; pass chain= to choose one"
        )

    def _msa_column(
        self, structure: str, residue_num: int, chain: Optional[str] = None
    ) -> Optional[int]:
        """MSA column for a PDB residue number."""
        sequence_index = self._sequence_index(structure, residue_num, chain)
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

    def _get_residue_name(
        self, structure: str, residue_num: int, chain: Optional[str] = None
    ) -> str:
        """Get residue name at a residue number."""
        sequence_index = self._sequence_index(structure, residue_num, chain)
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
