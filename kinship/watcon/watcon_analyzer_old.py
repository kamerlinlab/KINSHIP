from typing import Optional, List, Set, Tuple, Dict
import logging
from MDAnalysis import Universe
import numpy as np
from MDAnalysis.analysis.distances import distance_array
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.core.interaction_network import Interaction
from kinship.watcon.watcon_network import WatConNetwork
from tests.test_contacts import universe

logger = logging.getLogger(__name__)


class WatConAnalyzer(ContactAnalyzer):
    """Analyzer for water-mediated contacts (WatCon) in MD simulations.
    
    This class extends the ContactAnalyzer to specifically analyze water-mediated
    interactions, building a WatConNetwork to represent these interactions.
    
    Attributes:
        universe: MDAnalysis Universe object containing the trajectory and topology.
        watcon_network: WatConNetwork object to store detected water-mediated interactions.
    """
    
    def __init__(self, network: WatConNetwork):
        self.network = network
        self.contact_analyzer = ContactAnalyzer()

        self._residue_to_chain: Dict[int, str] = {}
        self._default_chain: Optional[str] = None
        self._active_chains: Set[str] = set()
        self.min_sequence_separation = 2  # Skip protein residues within 2 positions
        self.max_ca_distance = 10.0  # Maximum distance in Angstroms
        
 
    def set_default_chain(self, chain: str) -> None:
        """Set default chain for interactions in the network."""
        self._default_chain = chain.upper()
        logger.info(f"Set default chain to: {self._default_chain}")
    
    def set_active_chains(self, chains: Set[str]) -> None:
        """Set which chains to include in the analysis."""

        self._active_chains = {c.upper() for c in chains}
        logger.info(f"Set active chains to: {self._active_chains}")
    
    def analyze_trajectory(self,
                           topology: str ,
                           trajectory: Optional[str] = None,
                           protein_selection: str = "protein",
                           contact_cutoff: float = 3.5,
                           stride: int=1,
                           water_site_clustering: bool=True,
                           water_site_cutoff: float=2.0) -> WatConNetwork:
        """
        Analyze a trajectory for water contacts and populate network
        
        Args: 
            universe: MDAnalysis universe object
            contact_cutoff: distance cutoff for water contacts (default 3.5 Angstroms) #ANGLES TOO?
            stride: stride for trajectory analysis (default 1)  

        Returns: 
            Populated WatConNetwork with detected interactions

        Example:
            >>> import MDAnalysis as mda
            >>> universe = mda.Universe('protein.pdb', 'trajectory.xtc')
            >>> network = WatConNetwork('water_analysis')
            >>> analyzer = WatConAnalyzer(network)
            >>> analyzer.analyze_trajectory(universe, stride=5)
            >>> analyzer.identify_water_bridges()
            >>> print(network.analyze())
        """
        universe = Universe(topology, trajectory) if trajectory else Universe(topology)
        selected_atoms = universe.select_atoms(protein_selection)

        if len(selected_atoms) == 0:
            raise ValueError(f"No atoms selected with protein_selection: {protein_selection}")
        
        residues = selected_atoms.residues

        first_res = residues[0].resnum if len(residues) > 0 else 1  
        last_res = residues[-1].resnum if len(residues) > 0 else 1

        chains_to_analyze = self._determine_chains_to_analyze(selected_atoms)
        

        contact_result = self.contact_analyzer.analyze(
            topology=topology,
            trajectory=trajectory,
            first_res=first_res,
            last_res=last_res,
            stride=stride,
            fast=False #Change later
        )
                
        # Extract and add water interactions
        logger.debug("Extracting water-involving interactions...")
        water_interactions = self._extract_water_interactions(contact_result,
                                                              chains_to_analyze=chains_to_analyze,
                                                              clustering_enabled=water_site_clustering,
                                                              cluster_cutoff=water_site_cutoff)
                                                            
        logger.info(f"Found {len(water_interactions)} water-involving contacts")
        
        self.network.add_interactions(water_interactions)
        logger.info(f"Added interactions to network. Total interactions: {len(self.network.interactions)}")
        
        return self.network
    
    def analyze_trajectory(self,
                        topology: str,
                        trajectory: Optional[str] = None,
                        protein_selection: str = "protein",
                        contact_cutoff: float = 3.5,
                        stride: int = 1,
                        water_site_clustering: bool = True,
                        water_site_cutoff: float = 2.0) -> WatConNetwork:
        """Analyze trajectory with water-aware contact detection."""
        
        universe = Universe(topology, trajectory) if trajectory else Universe(topology)
        selected_atoms = universe.select_atoms(protein_selection)
        
        if len(selected_atoms) == 0:
            raise ValueError(f"No atoms selected with: {protein_selection}")
        
        residues = selected_atoms.residues
        first_res = residues[0].resnum if len(residues) > 0 else 1
        last_res = residues[-1].resnum if len(residues) > 0 else 1
        
        chains_to_analyze = self._determine_chains_to_analyze(selected_atoms)
        
        # Get candidate pairs using YOUR custom method
        candidate_pairs = self._get_candidate_pairs(universe, first_res, last_res)
        logger.info(f"Found {len(candidate_pairs)} candidate residue pairs")
        
        # Compute contacts for each pair (simplified example)
        contact_results = []
        for res1_num, res2_num in candidate_pairs:
            # Compute distance, interaction type, etc.
            # This is pseudocode - adapt to your ContactAnalyzer API
            contact = self._compute_contacts_for_pair(universe, res1_num, res2_num, contact_cutoff)
            if contact:
                contact_results.append(contact)
        
        # Create a mock result object
        class ContactResult:
            def __init__(self, interactions):
                self.interactions = interactions
        
        contact_result = ContactResult(contact_results)
        
        # Extract water interactions
        water_interactions = self._extract_water_interactions(
            contact_result,
            chains_to_analyze=chains_to_analyze,
            clustering_enabled=water_site_clustering,
            cluster_cutoff=water_site_cutoff
        )
        
        self.network.add_interactions(water_interactions)
        logger.info(f"Added {len(water_interactions)} interactions to network")
        
        return self.network
    
    def identify_water_bridges(self) -> List[Interaction]:
        """
        Identify water bridges in the network.
        
        Returns:
            List of Interaction objects representing water bridges.
        """
        logger.info("Identifying water bridges in the network...")
        water_bridges = self.network.identify_water_bridges()
        logger.info(f"Identified {len(water_bridges)} water bridges")
        return water_bridges
    
    def _determine_chains_to_analyze(self, selected_atoms) -> Set[str]:
        """Determine which chains to analyze based on user settings and selected atoms."""

        self._build_residue_chain_mapping(selected_atoms)
        chains_in_selection = set(self._residue_to_chain.values()) #This stuff should probably be universal, not just in watcon

        if self._active_chains:
            chains_to_analyze = self._active_chains & chains_in_selection
            if not chains_to_analyze:
                logger.warning(f"Active chains {self._active_chains} not in selection. Analyzing instead {chains_in_selection}")
                chains_to_analyze = chains_in_selection
        else:
            chains_to_analyze = chains_in_selection

        if self._default_chain is None:
            if chains_to_analyze:
                self._default_chain = sorted(chains_to_analyze)[0]
                logger.info(f"No default chain set. Using {self._default_chain} as default chain")
            else:
                self._default_chain = 'A'
                logger.warning(f"No chains found in selection. Defaulting to chain {self._default_chain}")
        return chains_to_analyze

    def _build_residue_chain_mapping(self, selected_atoms) -> None:
        """
        Build mapping of residue numbers to chain IDs

        """

        self._residue_to_chain.clear()
        residues = selected_atoms.residues

        has_chain_info = False
        for atom in selected_atoms:
            if hasattr(atom, 'chainID') and atom.chainID and atom.chainID.strip():
                has_chain_info = True
                break
        
        if has_chain_info:
            logger.info("Building residue to chain mapping using chainID from topology")
            self._build_from_chain_info(selected_atoms)
        else:
            logger.info("No chainID information found in topology. Building residue to chain mapping using default chain and residue number ranges")
            self._build_from_residue_gaps(residues)

    def _build_from_chain_info(self, selected_atoms) -> None:
        """Build residue-to-chain mapping from chainID attributes."""
        for atom in selected_atoms:
            resid = atom.residue.resnum
            if resid not in self._residue_to_chain:
                chain = getattr(atom, 'chainID', 'A').upper().strip()
                chain = chain if chain else 'A'
                self._residue_to_chain[resid] = chain
        
        chain_counts = {}
        for chain in self._residue_to_chain.values():
            chain_counts[chain] = chain_counts.get(chain, 0) + 1
        
        logger.debug(f"Built chain mapping from chainID: {chain_counts}")

    def _build_from_residue_gaps(self, residues) -> None:
        """
        Build residue-to-chain mapping by detecting gaps in residue numbers.
        
        When residue N+1 < residue N, assume a new chain starts.
        Assigns chains alphabetically: A, B, C, ...
        
        Args:
            residues: ResidueGroup from selected atoms
        """
        chain_letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        current_chain_idx = 0
        current_chain = chain_letters[current_chain_idx]
        last_resid = -1
        
        sorted_residues = sorted(residues, key=lambda r: r.resnum)
        
        for residue in sorted_residues:
            resid = residue.resnum
            
            # Detect gap (new chain)
            if last_resid >= 0 and resid < last_resid:
                current_chain_idx += 1
                if current_chain_idx >= len(chain_letters):
                    logger.warning(f"More than {len(chain_letters)} chains detected. "
                                  f"Cycling through alphabet.")
                    current_chain_idx = current_chain_idx % len(chain_letters)
                current_chain = chain_letters[current_chain_idx]
            
            self._residue_to_chain[resid] = current_chain
            last_resid = resid
        
        # Log assignment details
        chain_assignments = {}
        for resid, chain in self._residue_to_chain.items():
            if chain not in chain_assignments:
                chain_assignments[chain] = []
            chain_assignments[chain].append(resid)
        
        for chain in sorted(chain_assignments.keys()):
            resids = sorted(chain_assignments[chain])
            logger.debug(f"Chain {chain}: residues {resids[0]}-{resids[-1]} "
                        f"({len(resids)} residues)")

    def _extract_water_interactions(self,
                                    contact_result,
                                    chains_to_analyze: Set[str],
                                    clustering_enabled: bool = True,
                                    cluster_cutoff: float=2.0) -> List[Interaction]:
        """
        Extract water interactions from ContactAnalyzer result
        
        Optionally clusters water positions into sites

        Args:
            contact_result: Result object from ContactAnalyzer.analyze_trajectory()
            clustering_enabled: Whether to cluster water positions into sites (default True)
            cluster_cutoff: Distance cutoff for clustering water positions (default 2.0 Å)

        Returns:
            List of Interaction objects representing water-mediated contacts

        """

        water_interactions = []
        water_names = self.network._molecule_type_map.get('water', set())
        all_registered = self.network._get_all_molecule_residues()

        logger.debug(f"Registered water residue names: {water_names}" )
        logger.debug(f"All registered residues: {all_registered}")

        if clustering_enabled:
            logger.debug(f"Clustering water positions with cutoff {cluster_cutoff} Å")
            water_interactions = self._extract_with_clustering(contact_result,
                                                               water_names,
                                                               all_registered,
                                                               chains_to_analyze,
                                                               cluster_cutoff
                                                               )
        else:
            logger.debug("Extracting water interactions without clustering")
            water_interactions = self._extract_without_clustering(contact_result,
                                                                  water_names,
                                                                  all_registered,
                                                                  chains_to_analyze)
        return water_interactions
    

    def _extract_without_clustering(self,
                                    contact_result,
                                    water_names: Set[str],
                                    all_registered: Set[str],
                                    chains_to_analyze: Set[str]) -> List[Interaction]:
                
        """Extract water interactions without clustering
        
        This may be useful if you have really stable waters or really want to keep
        track of individual water molecules (i.e. tunnel/channel situation)"""

        water_interactions = []
        filtered_count = 0

        for contact in contact_result.interactions:
            res1_name = contact.res1_name.upper()
            res2_name = contact.res2_name.upper()

            is_water_or_mol1 = (res1_name in water_names or res1_name in all_registered)
            is_water_or_mol2 = (res2_name in water_names or res2_name in all_registered)

            if not (is_water_or_mol1 or is_water_or_mol2):
                continue

            chain1 = self._get_chain_from_residue(contact.res1_num)
            chain2 = self._get_chain_from_residue(contact.res2_num) 

            if not (self._chain_in_analysis(chain1, chains_to_analyze) or self._chain_in_analysis(chain2, chains_to_analyze)):
                continue

            res1_id = f"{res1_name}-{contact.res1_num}-{chain1}"
            res2_id = f"{res2_name}-{contact.res2_num}-{chain2}"

            inter_chain = chain1 != chain2

            interaction = Interaction(
                residue1=res1_id,
                residue2=res2_id,
                interaction_type=contact.interaction_type,
                distance=contact.distance,
                frequency=contact.frequency,
                energy=getattr(contact, 'energy', None),
                metadata={
                    'source': 'contact_analyzer',
                    'water_mediated': False,
                    'water_site_clustered': False,
                    'chain1': chain1,
                    'chain2': chain2,   
                    'inter_chain': inter_chain  
                }
            )
            water_interactions.append(interaction)
            filtered_count += 1
        
        logger.debug(f"Filtered {filtered_count} water interactions without clustering")
        return water_interactions
    
    def _extract_with_clustering(self,
                                 contact_result,
                                 water_names: Set[str], 
                                 all_registered: Set[str],  
                                 chains_to_analyze: Set[str],
                                 cluster_cutoff: float) -> List[Interaction]:
        """Extract water interactions using water clustering onto sites
    
        Args:
            contact_result: The contact result object containing all contacts
            water_names: Set of water residue names to consider
            all_registered: Set of all registered residue names
            chains_to_analyze: Set of chain IDs to analyze
            cluster_cutoff: Distance cutoff for clustering water molecules

        Returns:
            List of Interaction objects with clustered water sites
        """
        water_interactions = []
        water_contacts_by_protein: Dict[Tuple[str, int, str], List] = {}

        for contact in contact_result.interactions:
            res1_name = contact.res1_name.upper()
            res2_name = contact.res2_name.upper()
            
            is_water_or_mol1 = (res1_name in water_names or res1_name in all_registered)
            is_water_or_mol2 = (res2_name in water_names or res2_name in all_registered)
            
            if not (is_water_or_mol1 or is_water_or_mol2):
                continue
            
            # Determine which is water and which is protein
            if is_water_or_mol1 and not is_water_or_mol2:
                water_contact = contact
                protein_name = res2_name
                protein_num = contact.res2_num
                protein_chain = self._get_chain_from_residue(contact.res2_num)
            elif is_water_or_mol2 and not is_water_or_mol1:
                water_contact = contact
                protein_name = res1_name
                protein_num = contact.res1_num
                protein_chain = self._get_chain_from_residue(contact.res1_num)
            else:
                # Both water/molecule types
                water_contact = contact
                if res1_name in water_names:
                    protein_name = res2_name
                    protein_num = contact.res2_num
                    protein_chain = self._get_chain_from_residue(contact.res2_num)
                else:
                    protein_name = res1_name
                    protein_num = contact.res1_num
                    protein_chain = self._get_chain_from_residue(contact.res1_num)
            
            # Filter by active chains
            if not self._chain_in_analysis(protein_chain, chains_to_analyze):
                continue
            
            protein_key = (protein_name, protein_num, protein_chain)
            if protein_key not in water_contacts_by_protein:
                water_contacts_by_protein[protein_key] = []
            
            water_contacts_by_protein[protein_key].append({
                'contact': water_contact,
                'distance': water_contact.distance,
            })
        
        # Cluster waters per protein contact
        import numpy as np
        for protein_key, water_list in water_contacts_by_protein.items():
            clusters = self._cluster_water_positions(water_list, cluster_cutoff)
            
            for cluster_id, cluster_contacts in enumerate(clusters):
                # Representative water for this cluster
                rep_contact = min(cluster_contacts, key=lambda x: x['distance'])['contact']
                
                # Average frequency and distance
                avg_frequency = np.mean([c['contact'].frequency for c in cluster_contacts])
                avg_distance = np.mean([c['distance'] for c in cluster_contacts])
                
                # Get chains
                water_chain = self._get_chain_from_residue(rep_contact.res1_num)
                protein_chain = protein_key[2]
                
                water_name = rep_contact.res1_name.upper() if rep_contact else 'HOH'
                water_num = cluster_id
                
                res1_id = f"{water_name}-{water_num}-{water_chain}"
                res2_id = f"{protein_key[0]}-{protein_key[1]}-{protein_chain}"
                
                inter_chain = water_chain != protein_chain
                
                interaction = Interaction(
                    residue1=res1_id,
                    residue2=res2_id,
                    interaction_type=rep_contact.interaction_type,
                    distance=avg_distance,
                    frequency=avg_frequency,
                    energy=getattr(rep_contact, 'energy', None),
                    metadata={
                        'source': 'contact_analyzer',
                        'water_mediated': False,
                        'water_site_clustered': True,
                        'cluster_size': len(cluster_contacts),
                        'cluster_cutoff': cluster_cutoff,
                        'chain1': water_chain,
                        'chain2': protein_chain,
                        'inter_chain': inter_chain,
                    }
                )
                water_interactions.append(interaction)
        
        logger.debug(f"Clustered waters into {len(water_interactions)} sites")
        return water_interactions
    
    def _get_chain_from_residue(self, resid: int) -> str:
        """Get chain ID for a given residue number."""
        if resid in self._residue_to_chain:
            return self._residue_to_chain[resid]
        if self._default_chain:
            return self._default_chain  
        
        return 'A' #If nothing else is found
    
    def _chain_in_analysis(self, chain: str, chains_to_analyze: Set[str]) -> bool:  
        """Check if chain is included"""

        if not chains_to_analyze:
            return True
        return chain in chains_to_analyze
    
    @staticmethod
    def _cluster_water_positions(water_contacts: List[Dict], cutoff: float) -> List[List[Dict]]:
        """Cluster water positions based on distance"""

        if not water_contacts:
            return []
        
        clusters = []
        remaining = water_contacts.copy()

        while remaining:
            current_cluster = [remaining.pop(0)]
            cluster_distances = [c['distance'] for c in current_cluster]

            to_remove = []
            for i, water in enumerate(remaining):
                if any(abs(water['distance'] - d) <= cutoff for d in cluster_distances):
                    current_cluster.append(water)
                    cluster_distances.append(water['distance'])
                    to_remove.append(i)

            for i in reversed(to_remove):
                remaining.pop(i)    

            clusters.append(current_cluster)

        return clusters
    
    def _get_candidate_pairs(self,
                         universe: Universe,
                         first_res: int,
                         last_res: int) -> List[Tuple[int, int]]:
        """
        Get candidate residue pairs based on heavy atom distance pre-filtering.
        
        Overrides ContactAnalyzer method to include water molecules and other
        small molecules that don't have CA atoms.
        
        Args:
            universe: MDAnalysis Universe object
            first_res: First residue number
            last_res: Last residue number
            
        Returns:
            List of (res1_num, res2_num) tuples
        """
        # Select all heavy atoms (not just CA) to include waters
        heavy_atoms = universe.select_atoms(
            f"not name H* and resid {first_res}:{last_res}"
        )

        if len(heavy_atoms) == 0:
            return []
        
        # Calculate all pairwise distances
        distances = distance_array(
            heavy_atoms.positions, 
            heavy_atoms.positions
        )
        
        # Get residue numbers for each atom
        atom_resids = heavy_atoms.resids
        
        # Find pairs within distance cutoff
        pairs = set()
        n_atoms = len(atom_resids)
        
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                res1 = int(atom_resids[i])
                res2 = int(atom_resids[j])
                
                # Skip same residue
                if res1 == res2:
                    continue
                
                # Check sequence separation (only for protein residues)
                if abs(res2 - res1) < self.min_sequence_separation:
                    # Allow water-protein contacts regardless of separation
                    water_names = self.network._molecule_type_map.get('water', set())
                    res1_name = universe.residues[universe.residues.resids == res1][0].resname.upper()
                    res2_name = universe.residues[universe.residues.resids == res2][0].resname.upper()
                    
                    if res1_name not in water_names and res2_name not in water_names:
                        continue
                
                # Check distance cutoff
                if distances[i, j] > self.max_ca_distance:
                    continue
                
                # Add as sorted tuple to avoid duplicates
                pair = (min(res1, res2), max(res1, res2))
                pairs.add(pair)
        
        return list(pairs)
    
    def _compute_contacts_for_pair(self,
                               universe: Universe,
                               res1_num: int,
                               res2_num: int,
                               contact_cutoff: float,
                               stride: int = 1) -> List:
        """
        Compute contacts between two residues across trajectory.
        
        Args:
            universe: MDAnalysis Universe
            res1_num: First residue number
            res2_num: Second residue number
            contact_cutoff: Distance cutoff in Angstroms
            stride: Frame stride
            
        Returns:
            List of Contact objects
        """
        contacts = []
        
        # Get atoms for both residues
        try:
            res1_atoms = universe.select_atoms(f"resid {res1_num}")
            res2_atoms = universe.select_atoms(f"resid {res2_num}")
            
            if len(res1_atoms) == 0 or len(res2_atoms) == 0:
                return contacts
            
            res1_name = res1_atoms[0].residue.resname.upper()
            res2_name = res2_atoms[0].residue.resname.upper()
            
        except Exception as e:
            logger.debug(f"Error getting atoms for residues {res1_num}, {res2_num}: {e}")
            return contacts
        
        # Iterate through trajectory
        frame_count = 0
        contact_frames = 0
        
        for ts in universe.trajectory[::stride]:
            frame_count += 1
            
            # Calculate minimum distance between all atom pairs
            min_distance = float('inf')
            for atom1 in res1_atoms:
                for atom2 in res2_atoms:
                    dist = np.linalg.norm(atom1.position - atom2.position)
                    if dist < min_distance:
                        min_distance = dist
            
            # Check if contact within cutoff
            if min_distance <= contact_cutoff:
                contact_frames += 1
        
        # Create contact object if any frames had contact
        if contact_frames > 0:
            frequency = contact_frames / frame_count if frame_count > 0 else 0
            
            class Contact:
                def __init__(self):
                    self.res1_num = res1_num
                    self.res2_num = res2_num
                    self.res1_name = res1_name
                    self.res2_name = res2_name
                    self.distance = contact_cutoff  # Representative distance
                    self.frequency = frequency
                    self.interaction_type = "CONTACT"
                    self.energy = None
            
            contacts.append(Contact())
        
        return contacts
