"""Base class for interaction detectors."""

from abc import ABC, abstractmethod
from typing import Optional, List
import numpy as np
from MDAnalysis import Universe

from kinship.chemistry.registry import MAIN_CHAIN_PART_ATOMS
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.chemistry import DEFAULT_CHEMISTRY
from kinship.chemistry.ligand import ligand_chemistry
from kinship.core.endpoints import DEFAULT_WATER_NAMES, MoleculeKind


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


_WATER_NAMES_CACHE = "_kinship_water_names"


def install_water_names(universe, names) -> None:
    """Residue names the detectors treat as water for analyses on ``universe``."""
    universe.__dict__[_WATER_NAMES_CACHE] = frozenset(names)


def analysis_water_names(universe) -> frozenset:
    """Water residue names of the current analysis, or the defaults."""
    return universe.__dict__.get(_WATER_NAMES_CACHE, DEFAULT_WATER_NAMES)


def residue_chemistry(universe, res_num: int, chain: str, res_name: str):
    """Atom roles of a named ligand or nucleic-acid residue; None for protein and water.

    Protein atom roles stay in each detector's tables.
    """
    ligand = ligand_chemistry(universe, res_num, chain)
    if ligand is not None:
        return ligand
    entry = DEFAULT_CHEMISTRY.get(res_name)
    if entry is not None and entry.kind == MoleculeKind.NUCLEIC_ACID:
        return entry
    return None


def is_nucleic(chemistry) -> bool:
    return chemistry is not None and chemistry.kind == MoleculeKind.NUCLEIC_ACID


def is_ligand(chemistry) -> bool:
    return chemistry is not None and chemistry.kind == MoleculeKind.LIGAND


def chemistry_part(chemistry, atom_name: str) -> str:
    """Part label of an atom in a ligand (``whole``) or nucleotide (backbone ``bb``, sugar ``su``, base ``bs``)."""
    if is_ligand(chemistry):
        return "whole"
    if is_nucleic(chemistry):
        if atom_name in chemistry.backbone_atoms:
            return "bb"
        return "su" if atom_name in chemistry.sugar_atoms else "bs"
    return "mc" if atom_name in chemistry.backbone_atoms else "sc"


def nucleic_part_clauses(chemistry) -> dict:
    """Heavy-atom clause of each nucleotide part: backbone ``bb``, sugar ``su``, base ``bs``."""
    backbone = names_clause(chemistry.backbone_atoms)
    sugar = names_clause(chemistry.sugar_atoms)
    return {
        "bb": f"{backbone} and not name H*",
        "su": f"{sugar} and not name H*",
        "bs": f"not name H* and not {backbone} and not {sugar}",
    }


def atom_part(chemistry, atom_name: str) -> str:
    """Part label of one atom: from the chemistry record, else protein (and water) main chain by name."""
    if chemistry is not None:
        return chemistry_part(chemistry, atom_name)
    return "mc" if atom_name in MAIN_CHAIN_PART_ATOMS else "sc"


# A hydrogen within this distance of an N is bonded to it; heavy neighbors are
# within the longer one.
_NH_BOND = 1.3
_HEAVY_BOND = 1.75


def lone_pair_atoms(universe, res_num: int, chain: str = ""):
    """Atoms of one residue with a free lone pair: O, S, Se, and N without hydrogen.

    These accept halogen bonds and coordinate metals. An N must also have
    fewer than three heavy neighbors in the residue, which leaves out
    glycosidic and amide-like nitrogens; the protein backbone N is never one.
    Works from elements and distances, so protein, nucleic acid, ligands, and
    waters share one rule. Cached on the universe, since bonds do not change.
    """
    from kinship.chemistry.ligand import atom_element

    cache = universe.__dict__.setdefault(_RESIDUE_CACHE, {})
    key = ("lone_pairs", int(res_num), chain or "")
    atoms = cache.get(key)
    if atoms is not None:
        return atoms
    residue = residue_atoms(universe, res_num, chain)
    elements = [atom_element(atom) for atom in residue]
    hydrogens = residue[[element == "H" for element in elements]]
    heavy = residue[[element != "H" for element in elements]]
    is_protein = len(residue) and DEFAULT_CHEMISTRY.kind_for(
        str(residue.residues[0].resname)
    ) == MoleculeKind.PROTEIN
    keep = []
    for atom, element in zip(residue, elements):
        if element in ("O", "S", "SE"):
            keep.append(True)
        elif element == "N" and not (is_protein and atom.name == "N"):
            nearby_h = (
                len(hydrogens)
                and (np.linalg.norm(hydrogens.positions - atom.position, axis=1) < _NH_BOND).any()
            )
            heavy_neighbors = int(
                (np.linalg.norm(heavy.positions - atom.position, axis=1) < _HEAVY_BOND).sum()
            ) - 1
            keep.append(not nearby_h and heavy_neighbors < 3)
        else:
            keep.append(False)
    atoms = residue[np.asarray(keep, dtype=bool)] if len(residue) else residue
    cache[key] = atoms
    return atoms


def bonded_heavy_atom(universe, res_num: int, chain: str, atom):
    """The closest heavy atom of ``atom``'s residue bonded to it (within 2.0 Å), or None."""
    from kinship.chemistry.ligand import atom_element

    others = [
        other for other in residue_atoms(universe, res_num, chain)
        if other.index != atom.index and atom_element(other) != "H"
    ]
    if not others:
        return None
    distances = [float(np.linalg.norm(other.position - atom.position)) for other in others]
    closest = int(np.argmin(distances))
    return others[closest] if distances[closest] <= 2.0 else None


def names_clause(names) -> str:
    """``name A B C`` for a collection of atom names."""
    return "name " + " ".join(sorted(names))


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

    def _chemistry(self, universe: Universe, res_num: int, chain: str, res_name: str):
        """Atom roles of a named ligand or nucleic-acid residue; None for protein."""
        return residue_chemistry(universe, res_num, chain, res_name)

    def _get_residue_name(self, res_num: int, universe: Universe, chain: str = "") -> str:
        """Get residue name by residue number.
        
        Uses MDAnalysis selection to find the residue by its actual resid,
        not by array index.
        """
        residue = self._select_residue(universe, res_num, chain).residues
        if len(residue) == 0:
            raise ValueError(f"Residue number {res_num} not found in structure")
        return residue[0].resname
