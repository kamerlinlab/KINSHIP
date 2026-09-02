"""Base class for interaction detectors."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from MDAnalysis import Universe

#from kinship.contacts.contact_analyzer import DEFAULT_WATER_NAMES
from kinship.contacts.interaction_types import InteractionType

DEFAULT_WATER_NAMES = {"WAT", "HOH", "TIP3", "TIP4", "TIP5", "SOL", "H2O"}

@dataclass(init=False)
class Interaction:
    """Container for a detected interaction.
    
    Attributes:
        res1_name: Residue 1 name (e.g., 'ALA').
        res1_num: Residue 1 number.
        res2_name: Residue 2 name (e.g., 'GLY').
        res2_num: Residue 2 number.
        interaction_type: Type of interaction detected.
        res1_part: Part of residue 1 involved ('mc', 'sc', or 'wc').
        res2_part: Part of residue 2 involved ('mc', 'sc', or 'wc').
        distance: Representative distance (e.g., minimum distance).
        occupancy: Fraction of trajectory frames where interaction is present.
        chain1: Chain ID for residue 1 (optional).
        chain2: Chain ID for residue 2 (optional).
        metadata: Additional information about the interaction.
    """
    
    res1_name: str
    res1_num: int
    res2_name: str
    res2_num: int
    interaction_type: InteractionType
    res1_part: str = "sc"
    res2_part: str = "sc"
    distance: float = 0.0
    occupancy: float = 1.0  # Fraction of frames where interaction is present
    chain1: str = ""
    chain2: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    res1_water_info: Optional[Dict[str, int]] = field(default_factory=dict)
    res2_water_info: Optional[Dict[str, int]] = field(default_factory=dict)

    def __init__(
        self,
        res1_name: Optional[str] = None,
        res1_num: Optional[int] = None,
        res2_name: Optional[str] = None,
        res2_num: Optional[int] = None,
        interaction_type: InteractionType = InteractionType.VDW,
        res1_part: str = "sc",
        res2_part: str = "sc",
        distance: float = 0.0,
        occupancy: float = 1.0,
        chain1: str = "",
        chain2: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        res1_water_info: Optional[Dict[str, int]] = None,
        res2_water_info: Optional[Dict[str, int]] = None,
        residue1: Optional[str] = None,
        residue2: Optional[str] = None,
        frequency: Optional[float] = None,
        energy: Optional[float] = None,
    ):
        if residue1 is not None:
            res1_name, res1_num, chain1 = self._parse_residue(residue1)
        if residue2 is not None:
            res2_name, res2_num, chain2 = self._parse_residue(residue2)
        if res1_name is None or res1_num is None or res2_name is None or res2_num is None:
            raise TypeError("Both residues must be provided")
        if isinstance(interaction_type, str) and not isinstance(interaction_type, InteractionType):
            interaction_type = InteractionType.from_string(interaction_type)
        self.res1_name = res1_name
        self.res1_num = res1_num
        self.res2_name = res2_name
        self.res2_num = res2_num
        self.interaction_type = interaction_type
        self.res1_part = res1_part
        self.res2_part = res2_part
        self.distance = distance
        self.occupancy = occupancy if frequency is None else frequency
        self.chain1 = chain1
        self.chain2 = chain2
        self.metadata = metadata or {}
        if energy is not None:
            self.metadata.setdefault("energy", energy)
        self.res1_water_info = res1_water_info or {}
        self.res2_water_info = res2_water_info or {}

    @staticmethod
    def _parse_residue(identifier: str) -> Tuple[str, int, str]:
        parts = identifier.split("-")
        if len(parts) < 2:
            raise ValueError(f"Invalid residue identifier: {identifier}")
        return parts[0], int(parts[1]), parts[2] if len(parts) > 2 else ""

    @property
    def residue1(self) -> str:
        """Return the first residue in legacy identifier format."""
        return f"{self.res1_name}-{self.res1_num}-{self.chain1}"

    @property
    def residue2(self) -> str:
        """Return the second residue in legacy identifier format."""
        return f"{self.res2_name}-{self.res2_num}-{self.chain2}"

    @property
    def frequency(self) -> float:
        """Compatibility alias for occupancy."""
        return self.occupancy
    
    def to_string(self) -> str:
        """Convert to KIN-style string format."""
        return (
            f"{self.res1_name}{self.res1_num} {self.res2_name}{self.res2_num} "
            f"{self.interaction_type.to_string()} {self.res1_part}-{self.res2_part}"
        )
    
    def to_label(self) -> str:
        """Convert to KIF-style column label."""
        type_map = {
            InteractionType.SALT_BRIDGE: "Saltbr",
            InteractionType.HBOND: "Hbond",
            InteractionType.HYDROPHOBIC: "Hydrophobic",
            InteractionType.PI_PI: "PiPi",
            InteractionType.CATION_PI: "CationPi",
            InteractionType.VDW: "Other",
        }
        type_str = type_map.get(self.interaction_type, "Other")
        return f"{self.res1_num}{self.res1_name} {self.res2_num}{self.res2_name} {type_str}"
    
    def to_key(self) -> Tuple[str, str, str]:
        """Return a hashable key tuple for this interaction."""
        return (f"{self.res1_name}-{self.res1_num}-{self.chain1}", f"{self.res2_name}-{self.res2_num}-{self.chain2}", self.interaction_type)
    
    @property
    def residue_pair(self) -> Tuple[int, int]:
        """Return sorted residue pair tuple."""
        return (min(self.res1_num, self.res2_num), max(self.res1_num, self.res2_num))
    
    def __hash__(self):
        return hash((self.res1_num, self.res2_num, self.interaction_type, 
                     self.res1_part, self.res2_part))
    
    def __eq__(self, other):
        if not isinstance(other, Interaction):
            return False
        return (self.res1_num == other.res1_num and 
                self.res2_num == other.res2_num and
                self.interaction_type == other.interaction_type and
                self.res1_part == other.res1_part and
                self.res2_part == other.res2_part)

    @property
    def res1_residue_type(self) -> str:
        """Returns 'protein', 'water_individual', or 'water_cluster' """
        if self.res1_name in DEFAULT_WATER_NAMES:
            return 'water_individual'
        elif self.res1_name == 'WCL':
            return 'water_cluster'
        else:
            return 'protein'
    
    @property 
    def res2_residue_type(self) -> str: 
        """Returns 'protein', 'water_individual', or 'water_cluster' """
        if self.res2_name in DEFAULT_WATER_NAMES:
            return 'water_individual'
        elif self.res2_name == 'WCL':
            return 'water_cluster'
        else:
            return 'protein'
        
    def is_water_interaction(self) -> bool:
        """True if either residue is a water molecule (individual or cluster)."""
        return self.res1_residue_type.startswith('water') or self.res2_residue_type.startswith('water')

    def is_protein_water(self) -> bool:
        """True if one residue is protein and the other is water (individual or cluster)."""
        types = {self.res1_residue_type, self.res2_residue_type}
        return len(types) == 2 and 'protein' in types and any(t.startswith('water') for t in types)
    
    def get_water_cluster_id(self, res_num: int) -> Optional[int]:
        """Extract water cluster ID if the residue is a water cluster."""
        if res_num == self.res1_num and self.res1_residue_type == 'water_cluster':
            return int(self.res1_name[3:])  # Assuming format 'WCL{cluster_id}'
        elif res_num == self.res2_num and self.res2_residue_type == 'water_cluster':
            return int(self.res2_name[3:])
        else:
            return None

class InteractionDetector(ABC):
    """Abstract base class for interaction detectors.
    
    Each detector is responsible for identifying a specific type of
    non-covalent interaction between residue pairs.
    """
    
    @property
    @abstractmethod
    def interaction_type(self) -> InteractionType:
        """The type of interaction this detector identifies."""
        pass
    
    @property
    @abstractmethod
    def default_cutoff(self) -> float:
        """Default distance cutoff for this interaction type."""
        pass
    
    @abstractmethod
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
    ) -> Optional[List[Interaction]]:
        """
        Detect if an interaction exists between two residues.
        
        Args:
            res1_num: First residue number (1-indexed).
            res2_num: Second residue number (1-indexed).
            universe: MDAnalysis Universe object.
            
        Returns:
            List of Interaction objects if interaction(s) found,
            None otherwise.
        """
        pass
    
    def _get_residue_name(self, res_num: int, universe: Universe) -> str:
        """Get residue name by residue number.
        
        Uses MDAnalysis selection to find the residue by its actual resid,
        not by array index.
        """
        residue = universe.select_atoms(f"resid {res_num}").residues
        if len(residue) == 0:
            raise ValueError(f"Residue number {res_num} not found in structure")
        return residue[0].resname
