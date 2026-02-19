from typing import Optional, List, Tuple, Dict
import logging
from MDAnalysis import Universe
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.watcon.watcon_network import WatConNetwork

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


    def analyze_trajectory(self,
                           universe: Universe,
                           protein_selection: str = "protein",
                           contact_cutoff: float = 3.5,
                           stride: int=1) -> WatConNetwork:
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

        selected_atoms = universe.select_atoms(protein_selection)

        if len(selected_atoms) == 0:
            raise ValueError(f"No atoms selected with protein_selection: {protein_selection}")
        
        residues = selected_atoms.residues
        first_res = residues[0].resnum if len(residues) > 0 else 1  
        last_res = residues[-1].resum if len(residues) > 0 else 1

        logger.info(f"Selected {len(residues)} residues ({first_res}-{last_res}) containing {len(selected_atoms)} atoms")
        logger.info(f"Contact cutoff set to {contact_cutoff} Å, stride: {stride}")

        logger.debug(f"Running ContactAnalyzer.analyze_trajectory()")
        contact_result = self.contact_analyzer.analyze_trajectory(
            universe=universe,
            first_res=first_res,
            last_res=last_res,
            source_file="",
            stride=stride,
            distance_cutoff=contact_cutoff  
        )
                
        # Extract and add water interactions
        logger.debug("Extracting water-involving interactions...")
        water_interactions = self._extract_water_interactions(contact_result)
        logger.info(f"Found {len(water_interactions)} water-involving contacts")
        
        self.network.add_interactions(water_interactions)
        logger.info(f"Added interactions to network. Total interactions: {len(self.network.interactions)}")
        
        return self.network