"""Base class for interaction detectors."""

from abc import ABC, abstractmethod
from typing import Optional, List
from MDAnalysis import Universe

from kinship.core.interaction import Interaction
from kinship.contacts.interaction_types import InteractionType


def residue_atom_selection(res_num: int, chain: str = "", universe=None) -> str:
    """MDAnalysis clause for one residue, optionally limited to a chain/segment.

    AMBER prmtop topologies have segids but no chainIDs. Only attributes that
    exist on the universe topology are included in the selection.
    """
    selection = f"resid {int(res_num)}"
    if not chain:
        return selection
    clauses = []
    topology = getattr(universe, "_topology", None)
    if topology is None or hasattr(topology, "chainIDs"):
        clauses.append(f"chainID {chain}")
    if topology is None or hasattr(topology, "segids"):
        clauses.append(f"segid {chain}")
    if not clauses:
        return selection
    joined = clauses[0] if len(clauses) == 1 else f"({' or '.join(clauses)})"
    return f"{selection} and {joined}"


_RESIDUE_CACHE = "_kinship_residue_atoms"


def residue_atoms(universe, res_num: int, chain: str = "", names: Optional[str] = None):
    """Atoms of one residue, optionally narrowed by an atom clause such as ``"name CA"``.

    Equivalent to ``universe.select_atoms(f"{names} and {residue_atom_selection(...)}")``.
    Selections are cached on the universe because which atoms they hold never
    changes. Positions still follow the current frame. Selecting from the whole
    universe for every residue pair dominated single-structure analysis.
    """
    cache = universe.__dict__.setdefault(_RESIDUE_CACHE, {})
    key = (int(res_num), chain or "", names)
    atoms = cache.get(key)
    if atoms is None:
        if names is None:
            atoms = universe.select_atoms(residue_atom_selection(res_num, chain, universe))
        else:
            atoms = residue_atoms(universe, res_num, chain).select_atoms(names)
        cache[key] = atoms
    return atoms


def chain_of_atoms(atoms) -> str:
    """Chain/segment id used to disambiguate overlapping residue numbers."""
    if atoms is None or len(atoms) == 0:
        return ""
    atom = atoms[0]
    return str(getattr(atom, "chainID", "") or "")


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
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """
        Detect if an interaction exists between two residues.
        
        Args:
            res1_num: First residue number (1-indexed).
            res2_num: Second residue number (1-indexed).
            universe: MDAnalysis Universe object.
            chain1: Optional chain/segid for the first residue.
            chain2: Optional chain/segid for the second residue.
            
        Returns:
            List of Interaction objects if interaction(s) found,
            None otherwise.
        """
        pass
    
    def _select_residue(self, universe: Universe, res_num: int, chain: str = ""):
        """Select atoms for one residue, disambiguating by chain when given."""
        return residue_atoms(universe, res_num, chain)

    def _get_residue_name(self, res_num: int, universe: Universe, chain: str = "") -> str:
        """Get residue name by residue number.
        
        Uses MDAnalysis selection to find the residue by its actual resid,
        not by array index.
        """
        residue = self._select_residue(universe, res_num, chain).residues
        if len(residue) == 0:
            raise ValueError(f"Residue number {res_num} not found in structure")
        return residue[0].resname
