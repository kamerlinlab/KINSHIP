"""KIN-specific network analysis for conserved interactions."""

import warnings
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, List, Dict, Optional, Any, Set, Tuple, Union
import numpy as np
import pandas as pd

from kinship.core.interaction_network import InteractionNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.core.contact_result import ContactResult
from kinship.alignment.msa import MultipleSequenceAlignment, align_sequences, join_blocks
from kinship.alignment.structure_alignment import align_structures
from kinship.alignment.residue_mapping import ResidueMapper
from kinship.core.endpoints import MoleculeKind
from kinship.kin._msa_positions import StructurePositions, is_ligand_position, position_order
from kinship.alignment.sequence_utils import sequence_from_topology
from kinship.analysis.conservation import IdentityConservation, SpatialSiteConservation
from kinship.kin._msa_subtract import subtract_aligned

if TYPE_CHECKING:
    from kinship.visualization.network_operations import NetworkOperationResult


@dataclass
class SharedContact:
    """
    A contact shared across multiple aligned structures.

    Attributes:
        msa_pos1: MSA column for first residue, or a ligand position
            (``("ligand", label)``, or ``("ligand", label, chain)`` for a
            copy outside the main chain).
        msa_pos2: MSA column or ligand position for the second residue.
        structures: Set of structure names containing this contact.
        conservation_score: Fraction of structures with this contact.
        interaction_types: Dict mapping structure to interaction type.
        pdb_positions: Dict mapping structure to (res1, res2) residue numbers,
            in the order of msa_pos1 and msa_pos2.
        pdb_chains: Dict mapping structure to the (res1, res2) chain IDs.
        pdb_names: Dict mapping structure to the (res1, res2) residue names.
        occupancies: Dict mapping structure to the contact's occupancy there
            (fraction of frames; 1 for a single structure). When several
            interactions share the two positions, the most frequent one is
            used for the type, residues, and occupancy.
    """
    msa_pos1: Union[int, Tuple[str, ...]]
    msa_pos2: Union[int, Tuple[str, ...]]
    structures: Set[str]
    conservation_score: float
    interaction_types: Dict[str, str]
    pdb_positions: Dict[str, Tuple[int, int]]
    pdb_chains: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    pdb_names: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    occupancies: Dict[str, float] = field(default_factory=dict)

    @property
    def n_structures(self) -> int:
        return len(self.structures)

    def get_dominant_type(self) -> str:
        """Get the most common interaction type."""
        type_counts = Counter(self.interaction_types.values())
        return max(type_counts, key=type_counts.get) if type_counts else "unknown"


class KINNetwork(InteractionNetwork):
    """
    Network for analyzing conserved interactions across protein families (KIN).

    This class extends InteractionNetwork with the Key Interaction Networks (KIN)
    approach for identifying evolutionarily conserved non-covalent interaction
    networks across protein families.

    Contacts are matched across structures in one of two ways:

    - **Aligned** (after ``align()`` or ``from_structures()``): a contact is
      the pair of MSA columns of its two residues, whatever the interaction
      type. Use this for homologs with different numbering.
    - **Unaligned**: a contact matches only when its endpoints (name, number,
      chain, part) and type are identical. Use this for structures that share
      one numbering, such as an ensemble of the same protein.

    Inherits from InteractionNetwork:
    - Network comparison and merging
    - Scoring capabilities

    Example:
        >>> kin = KINNetwork.from_structures(["tem1.pdb", "ctxm.pdb", "shv1.pdb"], chain="A")
        >>> conserved = kin.find_conserved_interactions(0.8, structure="tem1")
        >>> print(kin.summary())
        >>> kin.visualize("conserved.pml", structure="tem1")
    """

    def __init__(self, name: str = "KINNetwork",
                 contact_analyzer_config: Dict=None):
        """
        Initialize a KINNetwork.

        Args:
            name: Name identifier for this network
            contact_analyzer_config: Keyword arguments for ContactAnalyzer.
        """
        super().__init__(name)
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.conserved_threshold: float = 0.5  # Fraction needed for conservation
        self.alignment: Optional[ResidueMapper] = None

    @classmethod
    def from_structures(
        cls,
        topologies: List[Union[str, Path]],
        *,
        names: Optional[List[str]] = None,
        chain: str = "A",
        align: bool = True,
        muscle_exe: str = "muscle",
        aligner: str = "auto",
        name: str = "KINNetwork",
        contact_analyzer_config: Optional[Dict] = None,
        **analyze_kwargs: Any,
    ) -> "KINNetwork":
        """
        Analyze contacts in each structure and align their sequences.

        Args:
            topologies: Structure files, one per protein.
            names: Structure IDs. Defaults to each file's stem.
            chain: Chain to align.
            align: Run the MSA after contact analysis.
            muscle_exe: Path to the MUSCLE executable.
            aligner: ``"auto"``, ``"pairwise"``, ``"muscle"`` or ``"structure"``; see :meth:`align`.
            name: Name of the network.
            contact_analyzer_config: Keyword arguments for ContactAnalyzer.
            **analyze_kwargs: Additional arguments for ContactAnalyzer.analyze().

        Returns:
            KINNetwork with one result per structure, aligned if ``align``.
        """
        topologies = [str(topology) for topology in topologies]
        names = list(names) if names is not None else [Path(t).stem for t in topologies]
        if len(names) != len(topologies):
            raise ValueError("names must have one entry per topology")
        kin = cls(name, contact_analyzer_config=contact_analyzer_config)
        print(f"Analyzing {len(topologies)} structures:")
        for structure_id, topology in zip(names, topologies):
            kin.add_structure(structure_id, topology=topology, **analyze_kwargs)
            n_contacts = kin.results[structure_id].n_interactions
            print(f"  - {structure_id}: {n_contacts} contacts ({topology})")
        if align:
            kin.align(chain=chain, muscle_exe=muscle_exe, aligner=aligner)
            print(f"Alignment length: {kin.alignment.msa.alignment_length}")
        return kin

    @property
    def contact_results(self) -> Dict[str, ContactResult]:
        """Compatibility alias for the canonical result mapping."""
        return self.results

    @property
    def structures(self) -> Dict[str, List[Interaction]]:
        """Derived per-structure interaction view."""
        return {
            source_id: list(result.interactions)
            for source_id, result in self.results.items()
        }

    @property
    def is_aligned(self) -> bool:
        """True when contacts are matched by MSA column."""
        return self.alignment is not None

    def add_structure(self, structure_id: str,
                      interactions: List[Interaction]=None,
                      topology: str=None,
                      trajectory: Optional[str] = None,
                      **analyze_kwargs: Any) -> None:
        """
        Add interactions from a specific structure either by providing interactions directly or by analyzing a structure with ContactAnalyzer.

        Args:
            structure_id: Identifier for the structure (e.g., PDB ID)
            interactions: List of interactions in this structure
            topology: Topology file for analysis
            trajectory: Trajectory file for analysis (optional)
            **analyze_kwargs: Additional arguments for ContactAnalyzer.analyze()
        """
        if interactions is not None:
            result = ContactResult(
                interactions=list(interactions),
                source_file=topology or structure_id,
                metadata={"source_id": structure_id},
            )
        elif topology is not None:
            options = {"include_waters": False, **analyze_kwargs}
            result = self.contact_analyzer.analyze(topology, trajectory, **options)
        else:
            raise ValueError("Provide interactions or topology")
        self.add_result(structure_id, result, replace=structure_id in self.results)
        if self.alignment is not None and structure_id not in self.alignment.msa.names:
            warnings.warn(
                f"Structure '{structure_id}' is not in the alignment; call align() again. "
                "Contacts are matched by identity until then.",
                stacklevel=2,
            )
            self.alignment = None

    def align(
        self,
        *,
        chain: str = "A",
        muscle_exe: str = "muscle",
        aligner: str = "auto",
        msa: Optional[MultipleSequenceAlignment] = None,
        residue_maps: Optional[Dict[str, Dict[int, Tuple[str, int]]]] = None,
        reference: Optional[str] = None,
        selections: Optional[Dict[str, Union[str, List[str]]]] = None,
    ) -> "KINNetwork":
        """
        Align the structures so contacts are matched by MSA column.

        Sequences are read with MDAnalysis from each structure's file (PDB,
        prmtop, psf, tpr, ...). By default two structures get a pairwise
        BLOSUM62 alignment with free end gaps, and three or more are aligned
        with MUSCLE (``muscle_exe``, then ``PATH``, then the running Python's
        ``bin``). ``aligner="structure"`` aligns them by structure instead
        (CE on CA atoms; see :func:`~kinship.alignment.structure_alignment.align_structures`),
        for homologs whose sequences align unreliably.

        Nucleic acid is aligned as its own block, by sequence (NUC.4.4 with
        U scored as T, or MUSCLE), and its columns follow the protein's.
        Every nucleic-acid chain is read, in file order. ``aligner="structure"``
        applies to the protein block only.
        ``metadata["alignment_method"]`` records which aligners were used.

        Args:
            chain: Protein chain to read sequences and residue numbers from.
                Files without chain IDs use every protein residue.
            muscle_exe: MUSCLE executable name or path.
            aligner: ``"auto"`` (pairwise for two structures, MUSCLE for more),
                ``"pairwise"`` (two structures only), ``"muscle"`` (any
                number), or ``"structure"``: each structure is aligned to
                ``reference`` by CE, and residues superposed onto the same
                reference residue share a column. Pass ``"muscle"`` to align
                two structures with MUSCLE. A required MUSCLE that is missing
                or fails raises an error. Ignored when ``msa`` is given.
            msa: A precomputed alignment whose sequence names are the
                structure IDs. Each row holds the protein residues followed
                by the nucleic-acid residues, as ``residue_maps`` lists them.
            residue_maps: Sequence index to (resname, PDB residue number,
                chain) per structure. Read from each structure file by
                default. The chain may be left out when no residue number
                repeats. Contacts are matched to columns by chain and
                number, so residues in chains that were not aligned have no
                column.
            reference: Reference structure ID. Defaults to the first structure.
            selections: Per structure ID, the residues to align in place of
                ``chain``: an MDAnalysis selection, or a list of selections
                joined in order (for example ``["resid 250:498", "resid 1:249"]``
                to align a dimer's second subunit first). Selected protein
                and nucleic-acid residues go to their own blocks, each in
                the order selected.

        Returns:
            This network.
        """
        if len(self.results) < 2:
            raise ValueError("Add at least two structures before aligning")
        selections = dict(selections or {})
        unknown = set(selections) - set(self.results)
        if unknown:
            raise ValueError(f"selections name unknown structures: {sorted(unknown)}")
        reference = reference or next(iter(self.results))
        read, paths = {}, {}
        if msa is None or residue_maps is None:
            for structure_id in self.results:
                path = self._structure_file(structure_id, required=msa is None)
                if path:
                    paths[structure_id] = path
                    read[structure_id] = sequence_from_topology(
                        path, chain=chain, selection=selections.get(structure_id)
                    )
        if msa is None:
            msa = _align_blocks(read, paths, reference, aligner, muscle_exe)
        missing =[structure_id for structure_id in self.results if structure_id not in msa.names]
        if missing:
            raise ValueError(f"Structures {missing} are not in the alignment ({msa.names})")
        if residue_maps is None:
            residue_maps = {structure_id: sequence.residue_map for structure_id, sequence in read.items()}
        self.alignment = ResidueMapper(
            msa,
            reference=reference,
            pdb_residue_mappings=residue_maps,
        )
        self.metadata["alignment_method"] = msa.method
        return self

    def _structure_file(self, structure_id: str, required: bool = False) -> Optional[str]:
        source = self.results[structure_id].source_file
        if source and Path(source).is_file():
            return str(source)
        if required:
            raise ValueError(
                f"Structure '{structure_id}' has no structure file to read a sequence from; "
                "pass msa= to align()"
            )
        return None

    def _resolve_structure(self, structure: Union[str, Path]) -> str:
        """Structure ID from an ID or from the path of its structure file."""
        if structure in self.results:
            return structure
        path = Path(structure)
        if path.is_file():
            for structure_id, result in self.results.items():
                source = result.source_file
                if source and Path(source).is_file() and Path(source).resolve() == path.resolve():
                    return structure_id
        known = ", ".join(self.results)
        raise ValueError(
            f"Unknown structure '{structure}'. Pass a structure ID or the file it was "
            f"analyzed from. This network has: {known}"
        )

    def _require_alignment(self, action: str) -> ResidueMapper:
        if self.alignment is None:
            raise ValueError(f"{action} needs an aligned network; call align() or use from_structures()")
        return self.alignment

    def _column_pairs(self, structure_id: str) -> Dict[Tuple, Interaction]:
        """Non-water contacts in one structure keyed by their ordered MSA positions.

        A position is an MSA column, or a ligand position for a named ligand,
        which is matched by label (and chain, for copies outside the main
        chain) instead of residue number; see ``kinship.kin._msa_positions``.
        """
        return dict(self._positioned(structure_id))

    def _positioned(self, structure_id: str):
        """(ordered positions, interaction) for each contact with two positions.

        The interaction's endpoints are swapped when needed so endpoint1 is
        on the first position.
        """
        for positions, interaction, _occupancy in self._positioned_with_occupancy(structure_id):
            yield positions, interaction

    def _positioned_with_occupancy(self, structure_id: str):
        """(ordered positions, interaction, occupancy) for each contact with two positions."""
        position = self._positions(structure_id)
        result = self.results[structure_id]
        for interaction, occupancy in zip(result.interactions, result._occupancy_values()):
            first = position(interaction.endpoint1)
            second = position(interaction.endpoint2)
            if first is None or second is None:
                continue
            if position_order(second) < position_order(first):
                first, second = second, first
                interaction = replace(
                    interaction, endpoint1=interaction.endpoint2, endpoint2=interaction.endpoint1
                )
            yield (first, second), interaction, float(occupancy)

    def _positions(self, structure_id: str) -> StructurePositions:
        def column_of(number, chain):
            return self.alignment.column(structure_id, number, chain=chain)

        return StructurePositions(self.results[structure_id].interactions, column_of)

    def _keys(self, structure_id: str) -> Set:
        """Contact keys used to compare structures."""
        if self.alignment is not None:
            return set(self._column_pairs(structure_id))
        return {interaction.key for interaction in self.results[structure_id].interactions}

    def shared_contacts(self, min_structures: int = 2) -> List[SharedContact]:
        """
        Contacts on the same MSA columns in at least ``min_structures`` structures.

        Interaction type is not compared. Each structure's type is kept in
        ``interaction_types``. A named ligand is matched by its comparison
        label (``ligands={"ATP": "LIG"}``) or residue name, so ``msa_pos`` is
        ``("ligand", label)`` on its side, or ``("ligand", label, chain)`` for
        a copy outside the structure's main chain. Water contacts are left out; use
        WatConNetwork for conserved water sites.

        Returns:
            SharedContact list, most conserved first.
        """
        self._require_alignment("shared_contacts()")
        raw_shared: Dict[Tuple, Dict[str, Any]] = {}
        fields = ("types", "pdb_positions", "pdb_chains", "pdb_names", "occupancies")
        for structure_id in self.results:
            for positions, interaction, occupancy in self._positioned_with_occupancy(structure_id):
                info = raw_shared.setdefault(
                    positions, {"structures": set(), **{name: {} for name in fields}}
                )
                info["structures"].add(structure_id)
                if occupancy < info["occupancies"].get(structure_id, -1.0):
                    continue  # keep the most frequent interaction on these positions
                first, second = interaction.endpoint1, interaction.endpoint2
                info["types"][structure_id] = interaction.interaction_type.to_string()
                info["pdb_positions"][structure_id] = (first.number, second.number)
                info["pdb_chains"][structure_id] = (first.chain, second.chain)
                info["pdb_names"][structure_id] = (first.name, second.name)
                info["occupancies"][structure_id] = occupancy
        raw_shared = {
            positions: info
            for positions, info in raw_shared.items()
            if len(info["structures"]) >= min_structures
        }
        n_structures = len(self.results)
        shared = [
            SharedContact(
                msa_pos1=msa_pos1,
                msa_pos2=msa_pos2,
                structures=info["structures"],
                conservation_score=len(info["structures"]) / n_structures,
                interaction_types=info["types"],
                pdb_positions=info["pdb_positions"],
                pdb_chains=info["pdb_chains"],
                pdb_names=info["pdb_names"],
                occupancies=info["occupancies"],
            )
            for (msa_pos1, msa_pos2), info in raw_shared.items()
        ]
        shared.sort(key=lambda c: (c.conservation_score, c.n_structures), reverse=True)
        return shared

    def find_conserved_interactions(
        self,
        min_conservation: Optional[float] = None,
        structure: Optional[Union[str, Path]] = None,
    ) -> List[Interaction]:
        """
        Identify interactions conserved across multiple structures.

        Args:
            min_conservation: Minimum fraction of structures (0-1) where
                            interaction must be present. Defaults to conserved_threshold
            structure: Aligned networks only. Structure ID, or its structure
                file, whose numbering the interactions use. A conserved
                contact that this structure lacks is projected onto its
                residues at the same MSA columns (``metadata["projected"]``),
                and dropped when either column is a gap. By default each
                contact comes from the first structure that has it.

        Returns:
            List of conserved interactions with occupancy set to conservation level.
            ``metadata["structures"]`` lists the structures that have each one.
        """
        if min_conservation is None:
            min_conservation = self.conserved_threshold
        if self.alignment is None:
            return self._find_identity_conserved(min_conservation)

        target = self._resolve_structure(structure) if structure is not None else None
        pairs = {structure_id: self._column_pairs(structure_id) for structure_id in self.results}
        conserved = []
        for contact in self.shared_contacts(min_structures=1):
            if contact.conservation_score < min_conservation:
                continue
            key = (contact.msa_pos1, contact.msa_pos2)
            source = next(s for s in self.results if s in contact.structures)
            interaction = pairs[source][key]
            projected = target is not None and target not in contact.structures
            if projected:
                interaction = self._project(interaction, source, target)
                if interaction is None:
                    continue
            elif target is not None:
                source = target
                interaction = pairs[target][key]
            conserved.append(Interaction(
                endpoint1=interaction.endpoint1,
                endpoint2=interaction.endpoint2,
                interaction_type=interaction.interaction_type,
                distance=interaction.distance,
                occupancy=contact.conservation_score,
                metadata={
                    **interaction.metadata,
                    "structures": sorted(contact.structures),
                    "msa_pos1": contact.msa_pos1,
                    "msa_pos2": contact.msa_pos2,
                    "source_structure": source,
                    "projected": projected,
                },
            ))
        return conserved

    def _find_identity_conserved(self, min_conservation: float) -> List[Interaction]:
        result = self.analyze_conservation("identity")
        conserved = []
        for record in result.conserved(min_conservation):
            interaction = record.representative
            conserved.append(Interaction(
                endpoint1=interaction.endpoint1,
                endpoint2=interaction.endpoint2,
                interaction_type=interaction.interaction_type,
                distance=interaction.distance,
                occupancy=record.score,
                metadata={**interaction.metadata, "structures": record.structures},
            ))
        return conserved

    def _project(self, interaction: Interaction, source: str, target: str) -> Optional[Interaction]:
        """Interaction from ``source`` renumbered to ``target``'s residues on the same columns.

        A ligand endpoint becomes ``target``'s ligand at the same ligand position.
        """
        endpoints = []
        chain = self._protein_chain(target)
        source_positions = self._positions(source)
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            if endpoint.kind == MoleculeKind.LIGAND:
                ligand = self._ligand_in(target, source_positions(endpoint))
                if ligand is None:
                    return None
                endpoints.append(ligand)
                continue
            column = self.alignment.column(source, endpoint.number, chain=endpoint.chain)
            if column is None:
                return None
            number = self.alignment.residue_at(target, column)
            if number is None:
                return None
            target_chain = self.alignment.chain_at(target, column)
            if target_chain is None:
                target_chain = chain if chain is not None else endpoint.chain
            endpoints.append(replace(
                endpoint,
                name=self.alignment.residue_name(target, number, chain=target_chain),
                number=number,
                chain=target_chain,
                atom=None,
                sequence_position=None,
                coordinate=None,
            ))
        return Interaction(
            endpoint1=endpoints[0],
            endpoint2=endpoints[1],
            interaction_type=interaction.interaction_type,
            distance=interaction.distance,
            metadata=dict(interaction.metadata),
        )

    def _ligand_in(self, structure_id: str, position):
        """The ligand endpoint at ``position`` in one structure, or None."""
        positions = self._positions(structure_id)
        for interaction in self.results[structure_id].interactions:
            for endpoint in (interaction.endpoint1, interaction.endpoint2):
                if endpoint.kind == MoleculeKind.LIGAND and positions(endpoint) == position:
                    return endpoint
        return None

    def _protein_chain(self, structure_id: str) -> Optional[str]:
        chains = Counter(
            endpoint.chain
            for interaction in self.results[structure_id].interactions
            for endpoint in (interaction.endpoint1, interaction.endpoint2)
            if not endpoint.is_water
        )
        return chains.most_common(1)[0][0] if chains else None

    def analyze_conservation(self, strategy="identity", **options):
        """Run a conservation method over this network's results.

        ``"identity"`` compares complete endpoint identities (replicas of one
        system); ``"spatial"`` scores shared water sites after superposition.
        Homologs are compared by MSA column or by structure after
        :meth:`align`, with :meth:`shared_contacts` and
        :meth:`find_conserved_interactions`.
        """
        if hasattr(strategy, "analyze"):
            engine = strategy
        else:
            engines = {"identity": IdentityConservation, "spatial": SpatialSiteConservation}
            if strategy not in engines:
                raise ValueError(f"Unknown conservation strategy {strategy!r}; use one of {sorted(engines)}")
            engine = engines[strategy](**options)
        return engine.analyze(self.results)

    def find_missing_interactions(
        self,
        target_structure: str,
        min_conservation: Optional[float] = None
    ) -> List[Interaction]:
        """
        Find conserved interactions missing in a target structure.

        Args:
            target_structure: Structure ID to check for missing interactions
            min_conservation: Minimum conservation threshold

        Returns:
            List of missing conserved interactions. When aligned, they are
            numbered for the target, and contacts on a gap in the target are
            left out.
        """
        if target_structure not in self.results:
            raise ValueError(f"Structure {target_structure} not found in network")
        structure = target_structure if self.alignment is not None else None
        return [
            interaction
            for interaction in self.find_conserved_interactions(min_conservation, structure=structure)
            if target_structure not in interaction.metadata["structures"]
        ]

    def calculate_network_similarity(
        self,
        structure1: str,
        structure2: str
    ) -> float:
        """
        Calculate similarity between two structures based on shared interactions.

        Args:
            structure1: First structure ID
            structure2: Second structure ID

        Returns:
            Jaccard similarity coefficient (0-1)
        """
        if structure1 not in self.results or structure2 not in self.results:
            raise ValueError("One or both structures not found")

        keys1 = self._keys(structure1)
        keys2 = self._keys(structure2)

        if len(keys1) == 0 and len(keys2) == 0:
            return 1.0

        intersection = len(keys1 & keys2)
        union = len(keys1 | keys2)

        return intersection / union if union > 0 else 0.0

    def get_similarity_matrix(self) -> pd.DataFrame:
        """
        Calculate pairwise similarity matrix for all structures.

        Returns:
            DataFrame with Jaccard similarity values
        """
        structure_ids = list(self.structures.keys())
        n = len(structure_ids)

        similarity_matrix = np.zeros((n, n))

        for i, struct1 in enumerate(structure_ids):
            for j, struct2 in enumerate(structure_ids):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                elif i < j:
                    sim = self.calculate_network_similarity(struct1, struct2)
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim

        return pd.DataFrame(
            similarity_matrix,
            index=structure_ids,
            columns=structure_ids
        )

    def get_structure_ids(self) -> List[str]:
        """
        Get list of structure IDs in the network.

        Returns:
            List of structure identifiers
        """
        return list(self.structures.keys())

    def subtract(
        self,
        network_a: Union[str, List[str]],
        network_b: Union[str, List[str]],
        name_a: Optional[str] = None,
        name_b: Optional[str] = None,
        match_type: bool = True,
        site_cutoff: float = 1.5,
        tolerance: Optional[float] = None,
    ) -> "NetworkOperationResult":
        """
        Contacts in ``network_a`` whose MSA columns are absent from ``network_b``.

        Needs an aligned network; for identity matching use
        ``kinship.visualization.subtract_networks``. A contact between
        protein residues is the ordered pair of MSA columns. A water, whether
        a cluster or an individual molecule, matches a water in the other
        structure when the two coordinates are within ``site_cutoff`` after
        superposition. The protein partner of that water still matches by
        MSA column. ``match_type=True`` also requires the interaction type.
        A hydrophobic contact and a van der Waals contact on the same columns
        are one side-chain packing interaction when the van der Waals contact
        includes both side chains. A main-chain-only van der Waals contact
        stays distinct. Protein residue numbers that are not in the alignment
        are omitted.

        Contact detection uses hard cutoffs, so a contact can be missing from
        ``network_b`` only because the same residues sit a few hundredths of
        an Å past the cutoff there. Each protein contact therefore reports
        ``b_distance``: the closest distance, in ``network_b``'s structure
        file, between the residues on the same MSA columns, measured over the
        atoms the detector uses (side-chain carbons for hydrophobic contacts,
        the contact's main-chain or side-chain atoms otherwise).
        ``b_structure`` names the structure it came from. Both are None when
        there is no structure file or a column is a gap.

        Args:
            network_a: Structure ID, or IDs, to subtract from.
            network_b: Structure ID, or IDs, to subtract.
            name_a: Label for the result. Defaults to the structure IDs.
            name_b: Label for the subtracted structures.
            match_type: Distinguish contacts that share columns but differ in type.
            site_cutoff: Distance in Å at which two waters are the same site.
            tolerance: Distance in Å. Drop a van der Waals or hydrophobic
                contact when its ``b_distance`` is within that detector's
                cutoff plus ``tolerance``. Hydrogen bonds, salt bridges and
                aromatic contacts also depend on angles or chemistry and are
                never dropped. None keeps every contact.

        Returns:
            NetworkOperationResult: ``msa_pos1`` and ``msa_pos2`` are the
                alignment columns. ``res1`` and ``res2`` are residue numbers
                in the structure from ``network_a`` that contributed the
                contact.
        """
        mapper = self._require_alignment("subtract()")
        cutoffs = {
            int_type.to_string(): detector.cutoff
            for int_type, detector in self.contact_analyzer.detectors.items()
            if int_type.to_string() in ("vdw", "hydrophobic") and hasattr(detector, "cutoff")
        }
        return subtract_aligned(
            self.results, mapper, network_a, network_b,
            name_a=name_a, name_b=name_b, match_type=match_type, site_cutoff=site_cutoff,
            tolerance=tolerance, cutoffs=cutoffs,
        )

    def project_to_structure(self, structure: str, min_structures: int = 2) -> List[Dict]:
        """
        Shared contacts in one structure's residue numbering.

        Returns:
            List of dicts with res1, res2, type, conservation_score and n_structures.
        """
        projected = []
        for contact in self.shared_contacts(min_structures):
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

    def compare(
        self,
        structures: Optional[List[str]] = None,
        min_occupancy: float = 0.0,
    ) -> pd.DataFrame:
        """Aligned contacts side by side, one row per pair of MSA positions.

        For each structure the row gives the residues at those positions
        (``NAME``+number, ``-`` at a gap, or the ligand label), the
        interaction type, and the occupancy; type and occupancy are empty
        where the contact is absent. ``present_in`` is ``"all"`` or the
        structures that have it (``"hs only"`` for one), and
        ``type_changed`` marks contacts present everywhere with more than
        one type. ``present_in`` is ``"both"`` instead of ``"all"`` for two
        structures. Contacts below ``min_occupancy`` count as absent.

        Args:
            structures: Structure IDs to compare. Defaults to all.
            min_occupancy: Occupancy (fraction of frames) a contact needs to
                count as present in a structure.
        """
        self._require_alignment("compare()")
        structures = list(structures or self.results)
        unknown = [structure for structure in structures if structure not in self.results]
        if unknown:
            raise ValueError(f"Unknown structure(s) {unknown}. This network has: {', '.join(self.results)}")
        rows = []
        for contact in self.shared_contacts(min_structures=1):
            present = [
                structure for structure in structures
                if structure in contact.structures
                and contact.occupancies.get(structure, 1.0) >= min_occupancy
            ]
            if not present:
                continue
            if len(present) == len(structures):
                present_in = "both" if len(structures) == 2 else "all"
            elif len(present) == 1:
                present_in = f"{present[0]} only"
            else:
                present_in = ", ".join(present)
            row = {
                "present_in": present_in,
                "ligand": any(is_ligand_position(p) for p in (contact.msa_pos1, contact.msa_pos2)),
                "msa_pos1": contact.msa_pos1,
                "msa_pos2": contact.msa_pos2,
            }
            for structure in structures:
                row[structure] = self._contact_label(contact, structure)
                here = structure in present
                row[f"{structure}_type"] = contact.interaction_types[structure] if here else ""
                row[f"{structure}_occupancy"] = contact.occupancies.get(structure) if here else None
            row["type_changed"] = len(present) == len(structures) and len(
                {contact.interaction_types[structure] for structure in structures}
            ) > 1
            rows.append(row)
        table = pd.DataFrame(rows)
        if table.empty:
            return table
        table["_order"] = [
            (position_order(a), position_order(b)) for a, b in zip(table["msa_pos1"], table["msa_pos2"])
        ]
        return table.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    def _contact_label(self, contact: SharedContact, structure: str) -> str:
        """``RES1-RES2`` in one structure; residues at the columns when the contact is absent there."""
        if structure in contact.pdb_names:
            names, numbers = contact.pdb_names[structure], contact.pdb_positions[structure]
            return "-".join(f"{name}{number}" for name, number in zip(names, numbers))
        labels = []
        for position in (contact.msa_pos1, contact.msa_pos2):
            if is_ligand_position(position):
                labels.append(position[1])
                continue
            number = self.alignment.residue_at(structure, position)
            labels.append("-" if number is None else f"{self.alignment.residue_name(structure, number)}{number}")
        return "-".join(labels)

    def to_dataframe(self, min_structures: int = 2) -> pd.DataFrame:
        """Shared contacts as a DataFrame, one row per MSA column pair.

        Unaligned networks return the per-interaction table instead.
        """
        if self.alignment is None:
            return super().to_dataframe()
        rows = [
            {
                'msa_pos1': contact.msa_pos1,
                'msa_pos2': contact.msa_pos2,
                'n_structures': contact.n_structures,
                'conservation_score': contact.conservation_score,
                'dominant_type': contact.get_dominant_type(),
                'structures': ','.join(sorted(contact.structures)),
            }
            for contact in self.shared_contacts(min_structures)
        ]
        return pd.DataFrame(rows)

    def summary(self, min_structures: int = 2) -> str:
        """Text summary of the shared contacts across aligned structures."""
        shared = self.shared_contacts(min_structures)
        n_structures = len(self.results)
        lines = [
            "Shared Network Analysis Summary",
            "=" * 40,
            f"Structures analyzed: {n_structures}",
        ]
        for structure_id, result in self.results.items():
            lines.append(f"  - {structure_id}: {result.n_interactions} contacts")
        lines.extend([
            "",
            f"Conservation threshold: {min_structures} structures",
            f"Shared contacts found: {len(shared)}",
            f"  - Present in ≥80% of structures: {sum(c.conservation_score >= 0.8 for c in shared)}",
            f"  - Present in ≥50% of structures: {sum(c.conservation_score >= 0.5 for c in shared)}",
        ])
        if shared:
            lines.append("")
            lines.append("Top 10 most conserved contacts:")
            for i, contact in enumerate(shared[:10]):
                lines.append(
                    f"  {i+1}. MSA({contact.msa_pos1}, {contact.msa_pos2}) - "
                    f"{contact.get_dominant_type()} ({contact.n_structures}/{n_structures} structures)"
                )
        return "\n".join(lines)

    def analyze(self) -> Dict[str, Any]:
        """
        Perform KIN conservation analysis on the network.

        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - conserved_interactions: List of conserved interactions
            - num_structures: Number of structures analyzed
            - similarity_matrix: Pairwise structure similarities
            - aligned: Whether contacts are matched by MSA column
            - n_shared: Shared contacts in at least two structures (aligned only)
        """
        # Get base analysis
        results = super().analyze()

        # Add KIN-specific analysis
        conserved = self.find_conserved_interactions()

        results.update({
            'num_structures': len(self.structures),
            'conserved_interactions': conserved,
            'num_conserved': len(conserved),
            'conservation_threshold': self.conserved_threshold,
            'aligned': self.is_aligned,
        })
        if self.is_aligned:
            results['n_shared'] = len(self.shared_contacts())

        if len(self.structures) > 1:
            results['similarity_matrix'] = self.get_similarity_matrix()

        return results

    def visualize(
        self,
        output_path: str,
        *,
        min_conservation: Optional[float] = None,
        structure: Optional[Union[str, Path]] = None,
        color_by_type: bool = True,
        ligand_color_by: str = "type",
    ) -> List[Path]:
        """Write conserved contacts as dashes and residue spheres, sized by conservation.

        Args:
            output_path: ``foo.pml`` writes
                ``visualization/foo_kin_conservation_{interactions,residues}.pml``.
            min_conservation: Minimum fraction of structures with the contact.
                Defaults to conserved_threshold.
            structure: Aligned networks only, and required there: the
                structure ID (or file) whose numbering the contacts are drawn
                in. Load that structure in PyMOL. Contacts it lacks are drawn
                on its residues at the same MSA columns.
            color_by_type: Color dashes by interaction type; otherwise red.
            ligand_color_by: See ``export_interactions_to_pymol``.

        Example:
            >>> kin.visualize("conserved.pml", structure="kin_ssoptp")
            >>> kin.visualize("all_shared.pml", structure="kin_ssoptp", min_conservation=0.0)
        """
        if self.is_aligned and structure is None:
            raise ValueError("An aligned KINNetwork needs structure= to choose the numbering to draw")
        from kinship.visualization.pymol_export import write_dual_pymol

        conserved = self.find_conserved_interactions(min_conservation, structure=structure)
        return write_dual_pymol(
            output_path,
            interactions=conserved,
            scores={interaction.key: interaction.occupancy for interaction in conserved},
            color_by_type=color_by_type,
            score_name="kin_conservation",
            ligand_color_by=ligand_color_by,
        )

    def __repr__(self) -> str:
        """String representation of the network."""
        aligned = ", aligned" if self.is_aligned else ""
        return (f"KINNetwork(name='{self.name}', "
                f"structures={len(self.structures)}, "
                f"interactions={len(self.interactions)}{aligned})")


def _align_blocks(read, paths, reference: str, aligner: str, muscle_exe: str) -> MultipleSequenceAlignment:
    """Align the protein block, then the nucleic-acid block, and join them.

    ``read`` maps each structure ID to its
    :class:`~kinship.alignment.sequence_utils.StructureSequence`.
    """
    protein = {name: sequence.protein for name, sequence in read.items() if sequence.protein}
    nucleic = {name: sequence.nucleic for name, sequence in read.items() if sequence.nucleic}
    blocks, methods = [], []
    if aligner == "structure":
        if not protein:
            raise ValueError(
                "aligner='structure' aligns protein CA atoms, and no structure has protein "
                "residues; nucleic acids are aligned by sequence, so use the default aligner"
            )
        blocks.append(align_structures(
            {name: (read[name].protein, read[name].protein_map) for name in protein},
            paths,
            reference=reference,
        ))
        methods.append(blocks[-1].method)
    elif protein:
        blocks.append(_sequence_block(protein, aligner, muscle_exe, nucleic=False))
        methods.append(blocks[-1].method)
    if nucleic:
        block = _sequence_block(
            nucleic, "auto" if aligner == "structure" else aligner, muscle_exe, nucleic=True
        )
        blocks.append(block)
        methods.append(f"nucleic acid: {block.method}")
    return join_blocks(list(read), blocks, "; ".join(methods))


def _sequence_block(sequences, aligner: str, muscle_exe: str, nucleic: bool) -> MultipleSequenceAlignment:
    """One block's alignment; a block only one structure has is its own row."""
    if len(sequences) == 1:
        return MultipleSequenceAlignment(sequences=dict(sequences), method="unaligned")
    return align_sequences(sequences, muscle_exe=muscle_exe, aligner=aligner, nucleic=nucleic)
