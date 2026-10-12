"""
Shared network analysis for KIN workflow.

Analyzes contacts across multiple PDB structures to identify
conserved/shared interaction networks.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from kinship.contacts.contact_analyzer import ContactAnalyzer

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.interaction_types import InteractionType
from kinship.alignment.msa import MSAAligner, MultipleSequenceAlignment
from kinship.alignment.residue_mapping import ResidueMapper


@dataclass
class SharedContact:
    """
    A contact shared across multiple structures.
    
    Attributes:
        msa_pos1: MSA column for first residue.
        msa_pos2: MSA column for second residue.
        structures: Set of structure names containing this contact.
        conservation_score: Fraction of structures with this contact.
        interaction_types: Dict mapping structure to interaction type.
        pdb_positions: Dict mapping structure to (res1, res2) PDB positions.
    """
    msa_pos1: int
    msa_pos2: int
    structures: Set[str]
    conservation_score: float
    interaction_types: Dict[str, str]
    pdb_positions: Dict[str, Tuple[int, int]]
    
    @property
    def n_structures(self) -> int:
        return len(self.structures)
    
    def get_dominant_type(self) -> str:
        """Get the most common interaction type."""
        type_counts = {}
        for int_type in self.interaction_types.values():
            type_counts[int_type] = type_counts.get(int_type, 0) + 1
        return max(type_counts, key=type_counts.get) if type_counts else "unknown"


@dataclass
class SharedNetworkResult:
    """
    Result of shared network analysis.
    
    Attributes:
        structures: List of structure names analyzed.
        msa: The MSA used for alignment.
        all_contacts: Dict mapping structure to ContactResult.
        shared_contacts: List of SharedContact objects.
        conservation_threshold: Min structures for "shared" classification.
    """
    structures: List[str]
    msa: MultipleSequenceAlignment
    all_contacts: Dict[str, ContactResult]
    shared_contacts: List[SharedContact]
    conservation_threshold: int
    
    @property
    def n_structures(self) -> int:
        return len(self.structures)
    
    @property
    def n_shared(self) -> int:
        return len(self.shared_contacts)
    
    def get_highly_conserved(self, min_fraction: float = 0.8) -> List[SharedContact]:
        """Get contacts present in at least min_fraction of structures."""
        return [
            c for c in self.shared_contacts
            if c.conservation_score >= min_fraction
        ]
    
    def get_structure_specific(self, structure: str) -> List[SharedContact]:
        """Get shared contacts that include a specific structure."""
        return [
            c for c in self.shared_contacts
            if structure in c.structures
        ]
    
    def to_dataframe(self):
        """Convert shared contacts to pandas DataFrame."""
        import pandas as pd
        
        rows = []
        for contact in self.shared_contacts:
            rows.append({
                'msa_pos1': contact.msa_pos1,
                'msa_pos2': contact.msa_pos2,
                'n_structures': contact.n_structures,
                'conservation_score': contact.conservation_score,
                'dominant_type': contact.get_dominant_type(),
                'structures': ','.join(sorted(contact.structures)),
            })
        
        return pd.DataFrame(rows)
    
    def project_to_structure(self, structure: str) -> List[Dict]:
        """
        Project shared contacts to PDB numbering for a specific structure.
        
        Returns list of dicts with res1, res2, type, conservation info.
        """
        projected = []
        for contact in self.shared_contacts:
            if structure in contact.pdb_positions:
                res1, res2 = contact.pdb_positions[structure]
                projected.append({
                    'res1': res1,
                    'res2': res2,
                    'type': contact.interaction_types.get(structure, contact.get_dominant_type()),
                    'conservation_score': contact.conservation_score,
                    'n_structures': contact.n_structures,
                })
        return projected
    
    def to_pymol(
        self,
        structure: str,
        output_path: str,
        mode: str = "conserved",
        min_conservation: float = 0.8,
        **kwargs,
    ) -> None:
        """
        Export network to PyMOL script.
        
        Args:
            structure: Structure name to project contacts onto.
            output_path: Path to save the PyMOL script.
            mode: "conserved" for highly conserved with uniform edges,
                  "full" for all shared contacts with conservation-weighted edges.
            min_conservation: Minimum conservation for "conserved" mode.
            **kwargs: Additional arguments passed to export function.
        
        Example:
            >>> result.to_pymol("kin_ssoptp", "conserved.pml", mode="conserved")
            >>> result.to_pymol("kin_ssoptp", "full.pml", mode="full")
        """
        from kinship.visualization.pymol_export import (
            export_conserved_network_to_pymol,
            export_full_network_to_pymol,
        )
        
        if mode == "conserved":
            options = {
                "min_conservation": min_conservation,
                "weighted": False,
                **kwargs,
            }
            export_conserved_network_to_pymol(
                shared_contacts=self.shared_contacts,
                structure=structure,
                output_path=output_path,
                **options,
            )
        elif mode == "full":
            export_full_network_to_pymol(
                shared_contacts=self.shared_contacts,
                structure=structure,
                output_path=output_path,
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'conserved' or 'full'.")
    
    def summary(self) -> str:
        """Generate a text summary of the shared network analysis."""
        lines = [
            f"Shared Network Analysis Summary",
            f"=" * 40,
            f"Structures analyzed: {self.n_structures}",
        ]
        
        for name in self.structures:
            n_contacts = self.all_contacts[name].n_interactions
            lines.append(f"  - {name}: {n_contacts} contacts")
        
        lines.extend([
            f"",
            f"Conservation threshold: {self.conservation_threshold} structures",
            f"Shared contacts found: {self.n_shared}",
        ])
        
        # Conservation breakdown
        conserved_80 = len(self.get_highly_conserved(0.8))
        conserved_50 = len(self.get_highly_conserved(0.5))
        
        lines.extend([
            f"  - Present in ≥80% of structures: {conserved_80}",
            f"  - Present in ≥50% of structures: {conserved_50}",
        ])
        
        # Top conserved contacts
        if self.shared_contacts:
            lines.append(f"")
            lines.append(f"Top 10 most conserved contacts:")
            
            sorted_contacts = sorted(
                self.shared_contacts,
                key=lambda c: (c.conservation_score, c.n_structures),
                reverse=True
            )
            
            for i, contact in enumerate(sorted_contacts[:10]):
                lines.append(
                    f"  {i+1}. MSA({contact.msa_pos1}, {contact.msa_pos2}) - "
                    f"{contact.get_dominant_type()} ({contact.n_structures}/{self.n_structures} structures)"
                )
        
        return "\n".join(lines)


class SharedNetworkAnalyzer:
    """
    Analyze shared interaction networks across multiple PDB structures.
    
    This implements the KIN workflow for finding conserved contacts
    across homologous proteins.
    
    Example:
        >>> analyzer = SharedNetworkAnalyzer()
        >>> result = analyzer.analyze(
        ...     pdb_files=['prot1.pdb', 'prot2.pdb', 'prot3.pdb'],
        ...     min_structures=2
        ... )
        >>> print(result.summary())
    """
    
    def __init__(
        self,
        interaction_types: Optional[List[InteractionType]] = None,
        scoring: str = "binary",
        muscle_exe: str = "muscle",
    ):
        """
        Initialize shared network analyzer.
        
        Args:
            interaction_types: Types of interactions to detect (default: all).
            scoring: Scoring method ("binary" or "sigmoid").
            muscle_exe: Path to MUSCLE executable.
        """
        self.interaction_types = interaction_types
        self.scoring = scoring
        self.muscle_exe = muscle_exe
    
    def analyze(
        self,
        pdb_files: List[Union[str, Path]],
        min_structures: int = 2,
        perform_msa: bool = True,
        chain: str = "A",
        verbose: bool = True,
    ) -> SharedNetworkResult:
        """
        Analyze shared contacts across multiple PDB structures.
        
        Args:
            pdb_files: List of paths to PDB files.
            min_structures: Minimum structures for a contact to be "shared".
            perform_msa: Whether to perform MSA for alignment.
            chain: Chain ID to analyze.
            verbose: Print progress information.
        
        Returns:
            SharedNetworkResult with all analysis data.
        """
        pdb_files = [Path(f) for f in pdb_files]
        
        # Extract structure names from filenames
        structure_names = [f.stem for f in pdb_files]
        
        if verbose:
            print(f"Analyzing {len(pdb_files)} structures:")
            for name, f in zip(structure_names, pdb_files):
                print(f"  - {name}: {f}")
        
        # Step 1: Extract contacts from each structure
        all_contacts = {}
        contact_analyzer = ContactAnalyzer(
            scoring=self.scoring,
            interaction_types=self.interaction_types,
        )
        
        if verbose:
            print("\nExtracting contacts...")
        
        for name, pdb_file in zip(structure_names, pdb_files):
            if verbose:
                print(f"  Processing {name}...")
            result = contact_analyzer.analyze(str(pdb_file))
            all_contacts[name] = result
            if verbose:
                print(f"    Found {result.n_interactions} contacts")
        
        # Step 2: Perform MSA
        if verbose:
            print("\nPerforming multiple sequence alignment...")
        
        msa_aligner = MSAAligner(muscle_path=self.muscle_exe)
        
        # Build chain_ids dict mapping stem to chain
        chain_ids = {f.stem: chain for f in pdb_files}
        
        msa_result = msa_aligner.align_pdb_files(
            pdb_files=[str(f) for f in pdb_files],
            chain_ids=chain_ids,
        )
        
        if verbose:
            print(f"  Alignment length: {msa_result.alignment_length}")
        
        # Step 3: Create residue mapper and find shared contacts
        if verbose:
            print("\nFinding shared contacts...")
        
        mapper = ResidueMapper(msa_result, reference=structure_names[0])
        
        # Convert contacts to format for mapper
        contacts_by_structure = {}
        for name, result in all_contacts.items():
            contact_list = []
            for interaction in result.interactions:
                int_type = interaction.interaction_type.to_string()
                contact_list.append((interaction.endpoint1.number, interaction.endpoint2.number, int_type))
            contacts_by_structure[name] = contact_list
        
        # Find shared contacts
        raw_shared = mapper.find_shared_contacts(
            contacts_by_structure,
            min_structures=min_structures,
        )
        
        # Convert to SharedContact objects
        shared_contacts = []
        n_structures = len(structure_names)
        
        for (msa_pos1, msa_pos2), info in raw_shared.items():
            shared_contacts.append(SharedContact(
                msa_pos1=msa_pos1,
                msa_pos2=msa_pos2,
                structures=info['structures'],
                conservation_score=len(info['structures']) / n_structures,
                interaction_types=info['types'],
                pdb_positions=info['pdb_positions'],
            ))
        
        # Sort by conservation
        shared_contacts.sort(
            key=lambda c: (c.conservation_score, c.n_structures),
            reverse=True
        )
        
        if verbose:
            print(f"  Found {len(shared_contacts)} shared contacts")
            conserved = len([c for c in shared_contacts if c.conservation_score >= 0.8])
            print(f"  Highly conserved (≥80%): {conserved}")
        
        return SharedNetworkResult(
            structures=structure_names,
            msa=msa_result,
            all_contacts=all_contacts,
            shared_contacts=shared_contacts,
            conservation_threshold=min_structures,
        )
    
    def _parse_contact_label(self, label: str) -> Tuple[int, int, str]:
        """
        Parse a contact label to extract residue numbers and type.
        
        Expected format: "123Ala-456Glu_hbond" or "A:123Ala-B:456Glu_hydrophobic"
        """
        import re
        
        # Split by underscore to get interaction type
        parts = label.rsplit('_', 1)
        contact_part = parts[0]
        int_type = parts[1] if len(parts) > 1 else "unknown"
        
        # Parse residue pairs
        res_parts = contact_part.split('-')
        
        def parse_residue(res_str: str) -> int:
            # Handle chain prefix like "A:123Ala"
            if ':' in res_str:
                res_str = res_str.split(':')[1]
            # Extract number from string like "123Ala"
            match = re.match(r'(\d+)', res_str)
            if match:
                return int(match.group(1))
            return 0
        
        res1 = parse_residue(res_parts[0]) if len(res_parts) > 0 else 0
        res2 = parse_residue(res_parts[1]) if len(res_parts) > 1 else 0
        
        return res1, res2, int_type
