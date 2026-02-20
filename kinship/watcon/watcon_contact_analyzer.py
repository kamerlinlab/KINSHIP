"""Water-aware contact analyzer that includes all heavy atoms, not just CA."""

import logging
from typing import List, Tuple, Optional
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array
from scipy.spatial import cKDTree


logger = logging.getLogger(__name__)


class Contact:
    """Simple Contact object with attributes matching ContactAnalyzer output."""
    
    def __init__(self,
                 res1_num: int,
                 res2_num: int,
                 res1_name: str,
                 res2_name: str,
                 distance: float,
                 frequency: float,
                 interaction_type: str = "WATERCONTACT",
                 energy: Optional[float] = None):
        self.res1_num = res1_num
        self.res2_num = res2_num
        self.res1_name = res1_name
        self.res2_name = res2_name
        self.distance = distance
        self.frequency = frequency
        self.interaction_type = interaction_type
        self.energy = energy


class ContactResult:
    """Container for contact analysis results."""
    
    def __init__(self, interactions: List[Contact]):
        self.interactions = interactions


class WatConContactAnalyzer:
    """
    Contact analyzer specifically designed for water molecules.
    
    Unlike ContactAnalyzer which only looks at CA atoms, this analyzer
    includes all heavy atoms to detect water-protein and water-water interactions.
    """
    
    def __init__(self):
        self.min_sequence_separation = 2  # Skip protein residues within 2 positions
        self.max_distance_cutoff = 15.0   # Maximum distance for pre-filtering
    
    def analyze(self,
                topology: str,
                trajectory: Optional[str] = None,
                residues: np.ndarray = None,
                stride: int = 1,
                contact_cutoff: float = 3.5,
                water_names: Optional[set] = None) -> ContactResult:
        """
        Analyze a structure/trajectory for contacts including water molecules.
        
        Args:
            topology: Path to topology file (PDB, GRO, etc)
            trajectory: Path to trajectory file (XTC, TRR, etc). If None, uses topology only
            first_res: First residue number to analyze
            last_res: Last residue number to analyze
            stride: Frame stride for trajectory
            contact_cutoff: Distance cutoff for contacts in Angstroms
            water_names: Set of water residue names (e.g., {'HOH', 'WAT'}). 
                        If None, defaults to common water names
            
        Returns:
            ContactResult object with .interactions list
        """
        if water_names is None:
            water_names = {'HOH', 'WAT', 'SOL', 'TIP3', 'H2O', 'SPC', 'TIP4'}
        
        logger.info(f"WatConContactAnalyzer: Analyzing {topology}")
        logger.debug(f"  Residues: {residues}, stride: {stride}")
        logger.debug(f"  Contact cutoff: {contact_cutoff} Å")
        logger.debug(f"  Water names: {water_names}")
        
        # Load universe
        try:
            universe = Universe(topology, trajectory) if trajectory else Universe(topology)
        except Exception as e:
            logger.error(f"Failed to load trajectory: {e}")
            raise
        
        # Get candidate pairs
        candidate_pairs = self._get_candidate_pairs(universe, residues, water_names)
        logger.info(f"Found {len(candidate_pairs)} candidate residue pairs")
        
        # Compute contacts
        contacts = []
        for res1_num, res2_num in candidate_pairs:
            pair_contacts = self._compute_contacts_for_pair(
                universe,
                res1_num,
                res2_num,
                contact_cutoff,
                stride
            )
            contacts.extend(pair_contacts)
        
        logger.info(f"Found {len(contacts)} total contacts")
        return ContactResult(contacts)
    
    def _get_candidate_pairs(self,
                            universe: Universe,
                            residues: np.ndarray,
                            water_names: set) -> List[Tuple[int, int]]:
        """
        Get candidate residue pairs based on heavy atom distance pre-filtering.
        
        Includes waters and other small molecules, not just protein CA atoms.
        
        Args:
            universe: MDAnalysis Universe
            first_res: First residue number
            last_res: Last residue number
            water_names: Set of water residue names
            
        Returns:
            List of (res1_num, res2_num) tuples
        """
        logger.debug("Getting candidate residue pairs...")
        
        # Select all heavy atoms (not just CA)
        try:
            resids = "resid " + " ".join(map(str, residues.resids))
            heavy_atoms = universe.select_atoms(
                f"not name H* and {resids}"
            )

        except Exception as e:
            logger.error(f"Failed to select heavy atoms: {e}")
            return []
        
        if len(heavy_atoms) == 0:
            logger.warning(f"No heavy atoms found in residues {resids}")
            return []
        
        logger.debug(f"Selected {len(heavy_atoms)} heavy atoms")
        
        # Calculate pairwise distances
        distances = distance_array(
            heavy_atoms.positions,
            heavy_atoms.positions
        )
        
        # Get residue info
        atom_resids = heavy_atoms.resids
        atom_resnames = heavy_atoms.resnames

        # Find pairs within distance cutoff
        pairs = set()
        n_atoms = len(atom_resids)
        
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                res1_num = int(atom_resids[i])
                res2_num = int(atom_resids[j])
                res1_name = atom_resnames[i].upper()
                res2_name = atom_resnames[j].upper()
                
                # Skip same residue
                if res1_num == res2_num:
                    continue
                
                # Check sequence separation (only for protein residues, not waters)
                if abs(res2_num - res1_num) < self.min_sequence_separation:
                    # Allow water-protein contacts regardless of separation
                    if res1_name not in water_names and res2_name not in water_names:
                        continue
                
                # Check distance pre-filter
                if distances[i, j] > self.max_distance_cutoff:
                    continue
                
                # Add as sorted tuple to avoid duplicates
                pair = (min(res1_num, res2_num), max(res1_num, res2_num))
                pairs.add(pair)
        
        logger.debug(f"Pre-filtered to {len(pairs)} candidate pairs")
        return list(pairs)
    
    def _compute_contacts_for_pair(self,
                                   universe: Universe,
                                   res1_num: int,
                                   res2_num: int,
                                   contact_cutoff: float,
                                   stride: int = 1) -> List[Contact]:
        """
        Compute contacts between two residues across trajectory.
        
        Args:
            universe: MDAnalysis Universe
            res1_num: First residue number
            res2_num: Second residue number
            contact_cutoff: Distance cutoff in Angstroms
            stride: Frame stride
            
        Returns:
            List of Contact objects (0 or 1 contact per pair)
        """
        # Get atoms for both residues
        try:
            res1_atoms = universe.select_atoms(f"resid {res1_num}")
            res2_atoms = universe.select_atoms(f"resid {res2_num}")
            
            if len(res1_atoms) == 0 or len(res2_atoms) == 0:
                return []
            
            res1_name = res1_atoms[0].residue.resname.upper()
            res2_name = res2_atoms[0].residue.resname.upper()
            
        except Exception as e:
            logger.debug(f"Error getting atoms for {res1_num}-{res2_num}: {e}")
            return []
        
        # Iterate through trajectory
        """""
        frame_count = 0
        contact_frames = 0
        min_distance = float('inf')
        
        for ts in universe.trajectory[::stride]:
            frame_count += 1
            
            # Calculate minimum distance between all atom pairs
            for atom1 in res1_atoms:
                for atom2 in res2_atoms:
                    dist = np.linalg.norm(atom1.position - atom2.position)
                    if dist < min_distance:
                        min_distance = dist
                    
                    # Check if contact within cutoff
                    if dist <= contact_cutoff:
                        contact_frames += 1
                        break  # Found contact for this frame
        """
        # Iterate through trajectory
        frame_count = 0
        contact_frames = 0
        min_distance = float('inf')

        for ts in universe.trajectory[::stride]:
            frame_count += 1

            # Extract coordinates as numpy arrays
            coords1 = res1_atoms.positions
            coords2 = res2_atoms.positions

            # Build KDTree for one residue
            tree = cKDTree(coords2)

            # Query nearest neighbor in res2 for each atom in res1
            distances, _ = tree.query(coords1, k=1)

            # Frame minimum distance
            frame_min = distances.min()

            # Update global minimum
            if frame_min < min_distance:
                min_distance = frame_min

            # Check contact
            if frame_min <= contact_cutoff:
                contact_frames += 1
        
        # Create contact object if any frames had contact
        if contact_frames > 0:
            frequency = contact_frames / frame_count if frame_count > 0 else 0
            
            contact = Contact(
                res1_num=res1_num,
                res2_num=res2_num,
                res1_name=res1_name,
                res2_name=res2_name,
                distance=min_distance,
                frequency=frequency,
                interaction_type="WATERCONTACT",
                energy=None
            )
            return [contact]
        
        return []