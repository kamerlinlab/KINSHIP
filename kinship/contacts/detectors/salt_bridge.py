"""Salt bridge interaction detector."""

from typing import Optional, List
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances

from kinship.chemistry.registry import C_TERMINAL_OXYGENS, N_TERMINAL_HYDROGENS, add_custom_atoms
from kinship.core.interaction_types import InteractionType
from kinship.contacts.detectors.base import (
    _RESIDUE_CACHE,
    InteractionDetector,
    chemistry_part,
    is_nucleic,
    names_clause,
    residue_atoms,
)
from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint


# Atom definitions for salt bridge detection
SB_RES_ATOMS_POSITIVE = {
    "LYS": "NZ",
    "LYSH": "NZ",
    "ARG": "NE NH1 NH2",
    "HIP": "ND1 NE2",
    "HSP": "ND1 NE2",
    "HISH": "ND1 NE2",
}
_PHOSPHATE_OXYGENS = "OP1 OP2 OP3 O1P O2P O3P O4P"
SB_RES_ATOMS_NEGATIVE = {
    "ASP": "OD1 OD2",
    "GLU": "OE1 OE2",
    "AS4": "OD1 OD2",
    "GL4": "OE1 OE2",
    "CYM": "SG",
    "SEP": f"OG {_PHOSPHATE_OXYGENS}",
    "TPO": f"OG1 {_PHOSPHATE_OXYGENS}",
    "PTR": f"OH OG {_PHOSPHATE_OXYGENS}",
    "CSP": f"SG {_PHOSPHATE_OXYGENS}",
}
add_custom_atoms(SB_RES_ATOMS_POSITIVE, "salt_bridge_positive", " ".join)
add_custom_atoms(SB_RES_ATOMS_NEGATIVE, "salt_bridge_negative", " ".join)


_C_TERMINAL_NAMES = " ".join(sorted(C_TERMINAL_OXYGENS))
_C_TERMINAL_CLAUSE = f"name {_C_TERMINAL_NAMES}"

def _c_terminal_resids(universe) -> set:
    """Residue numbers that carry a C-terminal oxygen (``C_TERMINAL_OXYGENS``), cached with the residue selections."""
    cache = universe.__dict__.setdefault(_RESIDUE_CACHE, {})
    if "c_terminal" not in cache:
        cache["c_terminal"] = set(universe.select_atoms(_C_TERMINAL_CLAUSE).resids.tolist())
    return cache["c_terminal"]


def _n_terminal_resids(universe) -> set:
    """Protein residue numbers that carry an N-terminal hydrogen (``N_TERMINAL_HYDROGENS``), cached."""
    from kinship.contacts.selections import protein_selection

    cache = universe.__dict__.setdefault(_RESIDUE_CACHE, {})
    if "n_terminal" not in cache:
        names = " ".join(sorted(N_TERMINAL_HYDROGENS))
        cache["n_terminal"] = set(
            universe.select_atoms(f"({protein_selection()}) and name {names}").resids.tolist()
        )
    return cache["n_terminal"]


class SaltBridgeDetector(InteractionDetector):
    """
    Detector for salt bridge interactions.
    
    Salt bridges form between positively charged residues (LYS, ARG, HIP, HSP)
    and negatively charged residues (ASP, GLU, CYM, phosphates, AS4/GL4), as well
    as with C-terminal carboxyl groups and charged N-terminal amines.
    
    Attributes:
        cutoff: Distance cutoff in Ångströms (default: 4.5).
        include_c_terminal: Whether to detect C-terminal salt bridges.
        include_n_terminal: Whether to detect N-terminal salt bridges.
    """
    
    def __init__(
        self, cutoff: float = 4.5, include_c_terminal: bool = True, include_n_terminal: bool = True
    ):
        self.cutoff = cutoff
        self.include_c_terminal = include_c_terminal
        self.include_n_terminal = include_n_terminal
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.SALT_BRIDGE
    
    @property
    def default_cutoff(self) -> float:
        return 4.5
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[List[Interaction]]:
        """Detect salt bridge between two residues."""
        results = []
        
        # Check standard salt bridge
        result = self._check_salt_bridge(res1_num, res2_num, universe, chain1, chain2)
        if result:
            results.append(result)
        
        # Check C-terminal salt bridge
        if self.include_c_terminal:
            result = self._check_c_terminal_salt_bridge(
                res1_num, res2_num, universe, chain1, chain2
            )
            if result:
                results.append(result)

        # Check N-terminal salt bridge
        if self.include_n_terminal:
            result = self._check_n_terminal_salt_bridge(
                res1_num, res2_num, universe, chain1, chain2
            )
            if result:
                results.append(result)
        
        return results if results else None
    
    def _check_salt_bridge(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[Interaction]:
        """Check for standard salt bridge between charged residues."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        if is_nucleic(chemistry1) and is_nucleic(chemistry2):
            return None
        positive1, negative1 = self._charged_atoms(universe, res1_num, chain1, res1_name, chemistry1)
        positive2, negative2 = self._charged_atoms(universe, res2_num, chain2, res2_name, chemistry2)

        # Closest (distance, atom on residue 1, atom on residue 2) over both charge directions.
        best = None
        for first, second in ((positive1, negative2), (negative1, positive2)):
            if first is None or second is None or len(first) == 0 or len(second) == 0:
                continue
            dists = distances.distance_array(first.positions, second.positions, box=universe.dimensions)
            index = np.unravel_index(np.argmin(dists), dists.shape)
            if best is None or dists[index] < best[0]:
                best = (float(dists[index]), first[index[0]].name, second[index[1]].name)
        if best is None or best[0] > self.cutoff:
            return None
        distance, atom1, atom2 = best
        part1 = chemistry_part(chemistry1, atom1) if chemistry1 is not None else "sc"
        part2 = chemistry_part(chemistry2, atom2) if chemistry2 is not None else "sc"
        return Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
            InteractionType.SALT_BRIDGE,
            distance=distance,
        )

    @staticmethod
    def _charged_atoms(universe, res_num, chain, res_name, chemistry):
        """(positive atoms, negative atoms) of one residue; None for a missing sign."""
        if chemistry is not None:
            positive, negative = chemistry.positive_atoms, chemistry.negative_atoms
            return (
                residue_atoms(universe, res_num, chain, names_clause(positive)) if positive else None,
                residue_atoms(universe, res_num, chain, names_clause(negative)) if negative else None,
            )
        positive = SB_RES_ATOMS_POSITIVE.get(res_name)
        negative = SB_RES_ATOMS_NEGATIVE.get(res_name)
        return (
            residue_atoms(universe, res_num, chain, f"name {positive}") if positive else None,
            residue_atoms(universe, res_num, chain, f"name {negative}") if negative else None,
        )
    
    def _check_c_terminal_salt_bridge(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[Interaction]:
        """Check for salt bridge with C-terminal carboxyl group."""
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)

        # Find C-terminal residues
        c_term_residues = _c_terminal_resids(universe)

        # One residue is a protein C-terminus, the other carries positive atoms.
        positive1, _ = self._charged_atoms(universe, res1_num, chain1, res1_name, chemistry1)
        positive2, _ = self._charged_atoms(universe, res2_num, chain2, res2_name, chemistry2)
        def positive_part(chemistry):
            return chemistry_part(chemistry, "") if chemistry is not None else "sc"

        if chemistry1 is None and res1_num in c_term_residues and positive2 is not None:
            c_term_num, c_term_chain, pos_atoms = res1_num, chain1, positive2
            part1, part2 = "mc", positive_part(chemistry2)
        elif chemistry2 is None and res2_num in c_term_residues and positive1 is not None:
            c_term_num, c_term_chain, pos_atoms = res2_num, chain2, positive1
            part1, part2 = positive_part(chemistry1), "mc"
        else:
            return None

        c_term_atoms = residue_atoms(universe, c_term_num, c_term_chain, f"name O {_C_TERMINAL_NAMES}")

        if len(c_term_atoms) == 0 or len(pos_atoms) == 0:
            return None

        dists = distances.distance_array(
            c_term_atoms.positions, pos_atoms.positions, box=universe.dimensions
        )

        min_dist = dists.min()
        if min_dist > self.cutoff:
            return None

        return Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
            InteractionType.SALT_BRIDGE,
            distance=min_dist,
        )

    def _check_n_terminal_salt_bridge(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
        chain1: str = "",
        chain2: str = "",
    ) -> Optional[Interaction]:
        """Check for a salt bridge with a charged N-terminal amine (its N atom).

        The partner's negative atoms are its charged side-chain atoms and, for
        another chain's C-terminus, its carboxylate oxygens (a head-to-tail
        contact, found here once).
        """
        res1_name = self._get_residue_name(res1_num, universe, chain1)
        res2_name = self._get_residue_name(res2_num, universe, chain2)
        chemistry1 = self._chemistry(universe, res1_num, chain1, res1_name)
        chemistry2 = self._chemistry(universe, res2_num, chain2, res2_name)
        n_term_residues = _n_terminal_resids(universe)
        c_term_residues = _c_terminal_resids(universe)

        def negative_atoms(res_num, chain, res_name, chemistry):
            """(atoms, part of each) of the partner's negative atoms."""
            groups = []
            _, negative = self._charged_atoms(universe, res_num, chain, res_name, chemistry)
            if negative is not None and len(negative):
                part = chemistry_part(chemistry, "") if chemistry is not None else "sc"
                groups.extend((atom, part) for atom in negative)
            if chemistry is None and res_num in c_term_residues:
                terminal = residue_atoms(universe, res_num, chain, f"name O {_C_TERMINAL_NAMES}")
                groups.extend((atom, "mc") for atom in terminal)
            return groups

        best = None
        for n_num, n_chain, n_chemistry, other in (
            (res1_num, chain1, chemistry1, (res2_num, chain2, res2_name, chemistry2)),
            (res2_num, chain2, chemistry2, (res1_num, chain1, res1_name, chemistry1)),
        ):
            if n_chemistry is not None or n_num not in n_term_residues:
                continue
            nitrogen = residue_atoms(universe, n_num, n_chain, "name N")
            partners = negative_atoms(*other)
            if len(nitrogen) == 0 or not partners:
                continue
            dists = distances.distance_array(
                nitrogen.positions,
                np.array([atom.position for atom, _ in partners]),
                box=universe.dimensions,
            )[0]
            index = int(np.argmin(dists))
            if best is None or dists[index] < best[0]:
                best = (float(dists[index]), n_num, partners[index][1])
        if best is None or best[0] > self.cutoff:
            return None
        distance, n_num, partner_part = best
        part1, part2 = ("mc", partner_part) if n_num == res1_num else (partner_part, "mc")
        return Interaction(
            Endpoint.from_residue(res1_name, res1_num, chain=chain1, part=part1),
            Endpoint.from_residue(res2_name, res2_num, chain=chain2, part=part2),
            InteractionType.SALT_BRIDGE,
            distance=distance,
        )
