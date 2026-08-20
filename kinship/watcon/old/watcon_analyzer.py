from typing import Optional, List, Set, Tuple, Dict
import logging
from MDAnalysis import Universe
import numpy as np

from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.core.interaction_network import Interaction
from kinship.watcon.watcon_network import WatConNetwork
from kinship.watcon.watcon_contact_analyzer import WatConContactAnalyzer

logger = logging.getLogger(__name__)


class WatConAnalyzer(ContactAnalyzer):
    """Analyzer for water-mediated contacts (WatCon) in MD simulations."""
    
    def __init__(self, network: WatConNetwork):
        self.network = network
        self.contact_analyzer = WatConContactAnalyzer()  # Use water-aware analyzer

        self._residue_to_chain: Dict[int, str] = {}
        self._default_chain: Optional[str] = None
        self._active_chains: Set[str] = set()
        self.min_sequence_separation = 2
        self.max_ca_distance = 10.0
        
        logger.debug(f"Initialized WatConAnalyzer with network: {network.name}")
    
    def set_default_chain(self, chain: str) -> None:
        """Set default chain for interactions in the network."""
        self._default_chain = chain.upper()
        logger.info(f"Set default chain to: {self._default_chain}")
    
    def set_active_chains(self, chains: Set[str]) -> None:
        """Set which chains to include in the analysis."""

        self._active_chains = {c.upper() for c in chains}
        logger.info(f"Set active chains to: {self._active_chains}")
    
    def analyze_trajectory(self,
                        topology: str,
                        trajectory: Optional[str] = None,
                        protein_selection: str = "protein",
                        contact_cutoff: float = 3.5,
                        stride: int = 1,
                        water_site_clustering: bool = True,
                        water_site_cutoff: float = 2.0) -> WatConNetwork:
        """Analyze trajectory with water-aware contact detection."""
        
        logger.info("Starting trajectory analysis with water-aware contact detection")
        
        universe = Universe(topology, trajectory) if trajectory else Universe(topology)
        selected_atoms = universe.select_atoms(f'sphzone 5.0 {protein_selection}')

        
        if len(selected_atoms) == 0:
            raise ValueError(f"No atoms selected with: {protein_selection}")
        
        residues = selected_atoms.residues
        #first_res = residues[0].resnum if len(residues) > 0 else 1
        #last_res = residues[-1].resnum if len(residues) > 0 else 1
        
        chains_to_analyze = self._determine_chains_to_analyze(selected_atoms)
        
        # Get water names from network
        water_names = self.network._molecule_type_map.get('water', set())

        # Use WatConContactAnalyzer for contact detection
        logger.debug("Running WatConContactAnalyzer.analyze()...")

        contact_result = self.contact_analyzer.analyze(
            topology=topology,
            trajectory=trajectory,
            residues=residues,
            stride=stride,
            contact_cutoff=contact_cutoff,
            water_names=water_names
        )
        
        logger.debug(f"Found {len(contact_result.interactions)} total contacts")
        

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
        
        # Handle both ResidueGroup and lists of residue objects
        if hasattr(residues, '__iter__'):
            sorted_residues = sorted(residues, key=lambda r: r.resnum if hasattr(r, 'resnum') else int(r))
        else:
            logger.error(f"Invalid residues type: {type(residues)}")
            return
        
        for residue in sorted_residues:
            # Handle both residue objects and numbers
            if hasattr(residue, 'resnum'):
                resid = residue.resnum
            else:
                resid = int(residue)
            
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
                                    contact_result: ContactAnalyzer.ContactResult,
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
            
            if res1_name in water_names:
                water_resname = contact.res1_name
                water_resnum  = contact.res1_num
                water_chain   = self._get_chain_from_residue(contact.res1_num)
            else:
                water_resname = contact.res2_name
                water_resnum  = contact.res2_num
                water_chain   = self._get_chain_from_residue(contact.res2_num)

            water_contacts_by_protein[protein_key].append({
                'contact': water_contact,
                'distance': water_contact.distance,
                'water_resname': water_resname,
                'water_resnum': water_resnum,
                'water_chain': water_chain,
            })
        
        # Cluster waters per protein contact
        import numpy as np
        for protein_key, water_list in water_contacts_by_protein.items():
            clusters = self._cluster_water_positions(water_list, cluster_cutoff)
            
            for cluster_id, cluster_contacts in enumerate(clusters):
                if len(cluster_contacts) <= 1:
                    continue
                # Representative water for this cluster
                rep_contact = min(cluster_contacts, key=lambda x: x['distance'])['contact']
                
                # Average frequency and distance
                avg_frequency = np.mean([c['contact'].frequency for c in cluster_contacts])
                avg_distance = np.mean([c['distance'] for c in cluster_contacts])
                
                # Get chains
                water_chain = protein_chain
                
                protein_chain = protein_key[2]
                
                rep_data = min(cluster_contacts, key=lambda x: x['distance'])

                water_name = rep_data['water_resname'].upper()
                water_chain = rep_data['water_chain']

                water_name = 'CLUS' #Label as cluster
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