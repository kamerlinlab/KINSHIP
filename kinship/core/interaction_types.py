"""Interaction type definitions for KINSHIP."""

from enum import Enum
from typing import Set


class InteractionType(str, Enum):
    """Enumeration of all supported interaction types."""
    
    SALT_BRIDGE = "saltbridge"
    HBOND = "hbond"
    HYDROPHOBIC = "hydrophobic"
    PI_PI = "pipi"
    CATION_PI = "cationpi"
    HALOGEN_BOND = "halogenbond"
    METAL = "metal"
    BASE_PAIR = "basepair"
    BASE_STACKING = "basestacking"
    VDW = "vdw"
    
    @classmethod
    def all_types(cls) -> Set["InteractionType"]:
        """Return all interaction types."""
        return set(cls)
    
    @classmethod
    def from_string(cls, name: str) -> "InteractionType":
        """Convert string to InteractionType.
        
        Args:
            name: String name of the interaction type (case-insensitive).
                  Accepts various aliases like 'saltbr', 'salt_bridge', 'hbond', etc.
        
        Returns:
            Corresponding InteractionType enum value.
            
        Raises:
            ValueError: If the name is not recognized.
        """
        mapping = {
            # Salt bridge aliases
            "saltbr": cls.SALT_BRIDGE,
            "salt_bridge": cls.SALT_BRIDGE,
            "saltbridge": cls.SALT_BRIDGE,
            "salt-bridge": cls.SALT_BRIDGE,
            # Hydrogen bond aliases
            "hbond": cls.HBOND,
            "h_bond": cls.HBOND,
            "hydrogen_bond": cls.HBOND,
            "hydrogenbond": cls.HBOND,
            # Hydrophobic aliases
            "hydrophobic": cls.HYDROPHOBIC,
            "hydro": cls.HYDROPHOBIC,
            # Pi-pi aliases
            "pi_pi": cls.PI_PI,
            "pi-pi": cls.PI_PI,
            "pipi": cls.PI_PI,
            "pi_stacking": cls.PI_PI,
            # Cation-pi aliases
            "cation_pi": cls.CATION_PI,
            "cation-pi": cls.CATION_PI,
            "cationpi": cls.CATION_PI,
            "cat_pi": cls.CATION_PI,
            # Halogen bond aliases
            "halogenbond": cls.HALOGEN_BOND,
            "halogen_bond": cls.HALOGEN_BOND,
            "halogen-bond": cls.HALOGEN_BOND,
            "halogen": cls.HALOGEN_BOND,
            "xbond": cls.HALOGEN_BOND,
            # Metal coordination aliases
            "metal": cls.METAL,
            "metal_coordination": cls.METAL,
            "metal-coordination": cls.METAL,
            "metalcoordination": cls.METAL,
            "basepair": cls.BASE_PAIR,
            "base_pair": cls.BASE_PAIR,
            "base-pair": cls.BASE_PAIR,
            "basestacking": cls.BASE_STACKING,
            "base_stacking": cls.BASE_STACKING,
            "base-stacking": cls.BASE_STACKING,
            # VdW aliases
            "vdw": cls.VDW,
            "van_der_waals": cls.VDW,
            "vanderwaals": cls.VDW,
            "other": cls.VDW,
        }
        
        normalized = name.lower().strip()
        if normalized not in mapping:
            raise ValueError(
                f"Unknown interaction type: '{name}'. "
                f"Valid types: {list(mapping.keys())}"
            )
        return mapping[normalized]
    
    def to_string(self) -> str:
        """Convert InteractionType to standardized string representation."""
        string_map = {
            self.SALT_BRIDGE: "saltbridge",
            self.HBOND: "hbond",
            self.HYDROPHOBIC: "hydrophobic",
            self.PI_PI: "pipi",
            self.CATION_PI: "cationpi",
            self.HALOGEN_BOND: "halogenbond",
            self.METAL: "metal",
            self.BASE_PAIR: "basepair",
            self.BASE_STACKING: "basestacking",
            self.VDW: "vdw",
        }
        return string_map[self]
    
    def __str__(self) -> str:
        """String representation."""
        return self.to_string()
