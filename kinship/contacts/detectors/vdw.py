"""Van der Waals interaction detector."""

from typing import Optional, List, Set
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import InteractionDetector, DetectedInteraction


class VanDerWaalsDetector(InteractionDetector):
    """
    Detector for Van der Waals interactions.
    
    VdW interactions are the fallback for residue pairs that don't form
    other specific interaction types. This detector classifies which parts
    of the residues (mainchain/sidechain) are involved.
    
    Attributes:
        cutoff: Distance cutoff for VdW contact (default: 4.5 Å).
    """
    
    def __init__(self, cutoff: float = 4.5):
        self.cutoff = cutoff
    
    @property
    def interaction_type(self) -> InteractionType:
        return InteractionType.VDW
    
    @property
    def default_cutoff(self) -> float:
        return 4.5
    
    def detect(
        self,
        res1_num: int,
        res2_num: int,
        universe: Universe,
    ) -> Optional[List[DetectedInteraction]]:
        """Detect VdW interactions between two residues."""
        res1_name = self._get_residue_name(res1_num, universe)
        res2_name = self._get_residue_name(res2_num, universe)
        
        # Select all heavy atoms
        res1_atoms = universe.select_atoms(f"not name H* and resid {res1_num}")
        res2_atoms = universe.select_atoms(f"not name H* and resid {res2_num}")
        
        if len(res1_atoms) == 0 or len(res2_atoms) == 0:
            return None
        
        # Quick check if any atoms are close enough
        all_dists = distance_array(res1_atoms.positions, res2_atoms.positions)
        if all_dists.min() > self.cutoff:
            return None
        
        # Select mainchain atoms
        res1_mc = universe.select_atoms(f"name N CA C O OXT and resid {res1_num}")
        res2_mc = universe.select_atoms(f"name N CA C O OXT and resid {res2_num}")
        
        # Select sidechain atoms (if not GLY)
        res1_sc = None
        res2_sc = None
        if res1_name != "GLY":
            res1_sc = universe.select_atoms(f"not name H* N CA C O and resid {res1_num}")
        if res2_name != "GLY":
            res2_sc = universe.select_atoms(f"not name H* N CA C O and resid {res2_num}")
        
        # Calculate minimum distances for each part combination
        min_dists = {}
        
        if len(res1_mc) > 0 and len(res2_mc) > 0:
            min_dists["mc-mc"] = distance_array(res1_mc.positions, res2_mc.positions).min()
        
        if res1_sc is not None and len(res1_sc) > 0 and len(res2_mc) > 0:
            min_dists["sc-mc"] = distance_array(res1_sc.positions, res2_mc.positions).min()
        
        if len(res1_mc) > 0 and res2_sc is not None and len(res2_sc) > 0:
            min_dists["mc-sc"] = distance_array(res1_mc.positions, res2_sc.positions).min()
        
        if res1_sc is not None and len(res1_sc) > 0 and res2_sc is not None and len(res2_sc) > 0:
            min_dists["sc-sc"] = distance_array(res1_sc.positions, res2_sc.positions).min()
        
        # Determine which parts are interacting
        res1_parts: Set[str] = set()
        res2_parts: Set[str] = set()
        overall_min_dist = float('inf')
        
        for parts, dist in min_dists.items():
            if dist <= self.cutoff:
                part1, part2 = parts.split("-")
                res1_parts.add(part1)
                res2_parts.add(part2)
                overall_min_dist = min(overall_min_dist, dist)
        
        if not res1_parts or not res2_parts:
            return None
        
        # Combine parts (wc = whole chain if both mc and sc)
        res1_part = "wc" if res1_parts == {"mc", "sc"} else list(res1_parts)[0]
        res2_part = "wc" if res2_parts == {"mc", "sc"} else list(res2_parts)[0]
        
        return [DetectedInteraction(
            res1_name=res1_name,
            res1_num=res1_num,
            res2_name=res2_name,
            res2_num=res2_num,
            interaction_type=InteractionType.VDW,
            res1_part=res1_part,
            res2_part=res2_part,
            distance=overall_min_dist,
        )]
