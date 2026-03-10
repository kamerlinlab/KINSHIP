"""WatCon-specific network analysis for conformational changes."""

from typing import List, Dict, Optional, Any, Tuple, Set
import logging
from kinship.core.interaction_network import Interaction, InteractionNetwork
from kinship.core.kinship_network import KINSHIPNetwork
logger = logging.getLogger(__name__)

class WatConNetwork(InteractionNetwork):
    """
    Network for analyzing water-mediated interactions and conformational changes (WatCon).

    Supports separate analysis of:
    - Water-protein interactions (direct HBonds between protein and water)
    - Water-water interactions (HBonds between water molecules)
    - Water bridges (protein-WAT-protein interactions mediated by water)
    - Water-ligand interactions (HBonds between ligand and water)
    - Water-ion interactions (HBonds between ions and water)

    Water is recognized by common residue names: HOH, WAT, SOL, TIP3, H2O
    Users can register custom molecule types (ligands, ions, etc.) or add additional
    water residue names.
    """
    # Initialize common water names -- users can add more via register_molecule_type
    DEFAULT_WATER_NAMES = {'HOH', 'WAT', 'SOL', 'TIP3', 'H2O'}

    def __init__(self, name: str = "WatConNetwork"):
        "Initialize WatConNetwork."
        super().__init__(name=name)
        self.water_residues: Set[int] = set()
        self.protein_residues: Set[int] = set()

        # Water is pre-populated with common names, but users can add more via register_molecule_type
        self._molecule_type_map: Dict[str, Set[str]] = {
            'water': self.DEFAULT_WATER_NAMES.copy(),
        }

        # Residue tracking for registered molecule types
        self._residue_tracking: Dict[str, Set[int]] = {
            'water': self.water_residues,
            'protein': self.protein_residues, 
        }
    
    def add_water_residue_names(self, residue_names: Set[str]) -> None:
        """Add additional residue names to be recognized as water."""
        residue_names_upper = {name.upper() for name in residue_names}
        self._molecule_type_map['water'].update(residue_names_upper)

    def register_molecule_type(self, molecule_type: str, residue_names: Set[str]) -> None:
        """ Register a custom molecule type with given residue names. """

        if molecule_type.lower() == 'water':
            raise ValueError("Use add_water_residue_names to add water residue names instead of register_molecule_type.") 
        
        if molecule_type.lower() == 'protein':
            raise ValueError("Protein is a reserved molecule type. Please use 'protein' when adding interactions involving protein residues.")    
        
        residue_names_upper = {name.upper() for name in residue_names}

        self._molecule_type_map[molecule_type] = residue_names_upper
        self._residue_tracking[molecule_type] = set()
    
    def register_molecule_types(self, molecule_type_definitions: Dict[str, Set[str]]) -> None:
        """ Register multiple custom molecule types with their respective residue names. """
        for molecule_type, residue_names in molecule_type_definitions.items():
            self.register_molecule_type(molecule_type, residue_names)

    def get_registered_molecule_types(self) -> Dict[str, Set[str]]:
        """Get the current mapping of molecule types to residue names."""
        return self._molecule_type_map

    def add_interaction(self, interaction: Interaction) -> None:
        """Add an interaction to the network, tracking water and protein residues."""
        super().add_interaction(interaction)
        self._categorize_residues(interaction)

    def add_interactions(self, interactions: List[Interaction]) -> None:
        """Add multiple interactions to the network."""
        super().add_interactions(interactions) 
        for interaction in interactions:
            self._categorize_residues(interaction)

    def _categorize_residues(self, interaction: Interaction) -> None:
        """
        Categorize residues by molecule type.
        
        Unregistered residues are categorized as 'other'.
        
        Args:
            interaction: Interaction object whose residues will be categorized
        """
        for residue in [interaction.residue1, interaction.residue2]:
            # Extract residue name from format: "HOH-0-A" or "GLY-10-B"
            parts = residue.split('-')
            if len(parts) < 2:
                logger.warning(f"Invalid residue format: {residue}")
                continue
            
            resname = parts[0].upper()
            
            categorized = False
            for molecule_type, residue_names in self._molecule_type_map.items():
                if resname in residue_names:
                    # Store the full residue identifier, not just the number
                    self._residue_tracking[molecule_type].add(residue)
                    categorized = True
                    break
            
            if not categorized:
                # Default to 'other' if no match found
                if 'other' not in self._residue_tracking:
                    self._residue_tracking['other'] = set()
                self._residue_tracking['other'].add(residue)


    def _classify_residue(self, resname: str) -> str:
        """Classify a residue name into a molecule type."""
        resname_upper = resname.upper()
        for molecule_type, residue_names in self._molecule_type_map.items():
            if resname_upper in residue_names:
                return molecule_type
        return 'other'  # Default category for unrecognized residues
    
    def _get_molecule_type_for_residue(self, resid: int) -> Optional[str]:
        """Get the molecule type for a residue identifier"""

        for molecule_type, residue_ids in self._residue_tracking.items():
            if resid in residue_ids:
                return molecule_type
        return None  # Unknown molecule type

    def get_interactions_between_types(self, 
                                       molecule_type1: str, 
                                       molecule_type2: str, 
                                       interaction_type: Optional[str] = None, 
                                       min_frequency: float = 0.0) -> List[Interaction]:
        """
        Get interactions between two molecule types
        
        Args:
            molecule_type1: First molecule type (e.g. 'protein', 'water')
            molecule_type2: Second molecule type (e.g. 'protein', 'water')
            interaction_type: Optional filter for specific interaction type (e.g. 'HBOND')
            min_frequency: Minimum frequency threshold for interactions to be included  
        
        Returns: 
            List of interactions between types


        Example:
            >>> # Get water-protein interactions
            >>> wp = network.get_interactions_between_types('water', 'protein')
            >>> # Get water-water interactions
            >>> ww = network.get_interactions_between_types('water', 'water')
            >>> # Get water-ion interactions above 50% occupancy
            >>> wi = network.get_interactions_between_types('water', 'ion', min_frequency=0.5)
        """

        filtered = []
        for interaction in self.interactions:
            type1 = self._get_molecule_type_for_residue(interaction.residue1)
            type2 = self._get_molecule_type_for_residue(interaction.residue2)

            if (type1 == molecule_type1 and type2 == molecule_type2) or (type1 == molecule_type2 and type2 == molecule_type1):
                if interaction_type is None or interaction.interaction_type == interaction_type:
                    if interaction.frequency >= min_frequency:
                        filtered.append(interaction)
        return filtered
    
    def get_water_water_interactions(self, 
                                    interaction_type: Optional[str] = None, 
                                    min_frequency: float = 0.0) -> List[Interaction]:
        """Get water-water interactions with optional filters."""
        return self.get_interactions_between_types('water', 'water', 
                                                   interaction_type, min_frequency)

    def get_water_protein_interactions(self, 
                                       interaction_type: Optional[str] = None, 
                                       min_frequency: float = 0.0) -> List[Interaction]:
        """Get water-protein interactions with optional filters."""
        return self.get_interactions_between_types('water', 'protein', 
                                                   interaction_type, min_frequency) 
    
    def get_water_ion_interactions(self, 
                                   interaction_type: Optional[str] = None, 
                                   min_frequency: float = 0.0) -> List[Interaction]:
        """Get water-ion interactions with optional filters."""
        return self.get_interactions_between_types('water', 'ion', 
                                                   interaction_type, min_frequency)

    def get_water_ligand_interactions(self, 
                                      interaction_type: Optional[str] = None, 
                                      min_frequency: float = 0.0) -> List[Interaction]:
        """Get water-ligand interactions with optional filters."""
        return self.get_interactions_between_types('water', 'ligand', 
                                                   interaction_type, min_frequency)

    def get_water_bridges(self, min_frequency: float = 0.0) -> List[Interaction]:
        """
        Get water-mediated bridges (protein-HOH-protein interactions).
        
        These are interactions where a water molecule bridges two protein residues.
        They should be marked with metadata['water_mediated'] = True during analysis.
        
        Args:
            min_frequency: Minimum frequency threshold
            
        Returns:
            List of water bridge interactions
            
        Example:
            >>> bridges = network.get_water_bridges()
            >>> strong_bridges = network.get_water_bridges(min_frequency=0.5)
        """
        filtered = []
        for interaction in self.interactions:
            if interaction.metadata.get('water_mediated', False):
                if interaction.frequency >= min_frequency:
                    filtered.append(interaction)
        
        return filtered
    
    def _get_all_molecule_residues(self) -> Set[str]:
        """
        Get all registered residue names across all molecule types.
        
        Returns:
            Set of all registered residue names (e.g., {'HOH', 'LIG', 'NA', 'CL'})
        """
        all_residues = set()
        for residue_names in self._molecule_type_map.values():
            all_residues.update(residue_names)
        return all_residues

    def get_registered_molecule_types(self) -> Dict[str, Set[str]]:
        """
        Get all registered molecule types and their residue names.
        
        Returns:
            Dict mapping molecule type name to set of residue names
            Example: {'water': {'HOH', 'WAT'}, 'ligand': {'LIG'}}
        """
        return self._molecule_type_map.copy()

    def get_interactions(self, interaction_type: Optional[str] = None,
                         min_frequency: float = 0.0) -> List[Interaction]:
        """
        Get all interactions with optional filtering

        Note: min_frequency may need adjustment for exchangeable waters

        Args:
            interaction_type: Optional filter for specific interaction type (e.g. 'HBOND')
            min_frequency: Minimum frequency threshold for interactions to be included

        Returns:
            List of interactions matching criteria
        """

        filtered = []
        for interaction in self.interactions:
            # Only filter if interaction_type is specified; otherwise include all types
            if interaction_type is not None and interaction.interaction_type != interaction_type:
                continue
            if interaction.frequency >= min_frequency:
                filtered.append(interaction)
        return filtered 
    
    def analyze(self) -> Dict[str, Any]:
        """
        Analyze water interaction network
        
        Returns:
            Dictionary with statistics across all molecule types
        """

        if not self.interactions:
            return {
            'n_total_interactions': 0,
            'molecule_types': list(self._molecule_type_map.keys()),
            'n_water_water': 0,
            'n_water_protein': 0,
            'n_water_ion': 0,
            'n_water_bridges': 0,
            'mean_frequency': 0.0,
        }

        ww = len(self.get_water_water_interactions())
        wp = len(self.get_water_protein_interactions())      
        wi = len(self.get_water_ion_interactions())
        wl = len(self.get_water_ligand_interactions())
        wb = len(self.get_water_bridges())

        mean_freq = (
            sum(i.frequency for i in self.interactions) / len(self.interactions)
            if self.interactions else 0.0
        )

        return {
            'n_total_interactions': len(self.interactions),
            'molecule_types': list(self._molecule_type_map.keys()),
            'n_water_water': ww,
            'n_water_protein': wp,
            'n_water_ion': wi,
            'n_water_ligand': wl,
            'n_water_bridges': wb,
            'mean_frequency': mean_freq,
        }
    
    def __repr__(self) -> str:
        return f"WatConNetwork(name={self.name}, interactions={len(self.interactions)}, molecule_types={list(self._molecule_type_map.keys())})" 
    

    def identify_water_bridges(self) -> List[Interaction]:
        """
        Identify water-mediated bridges (protein-HOH-protein interactions).

        """
        bridges = []
        wp_interactions = self.get_water_protein_interactions(interaction_type='HBOND')
        water_to_proteins: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}    

        for interaction in wp_interactions:
            type1 = self._classify_residue(interaction.residue1.split('-')[0])
            type2 = self._classify_residue(interaction.residue2.split('-')[0])  

            water_id = interaction.residue1 if type1 == 'water' else interaction.residue2
            protein_id = interaction.residue2 if type1 == 'water' else interaction.residue1      

            water_parts = water_id.split('-')   
            protein_parts = protein_id.split('-')   

            water_key = (water_parts[0], int(water_parts[1]))
            protein_key = (protein_parts[0], int(protein_parts[1])) 

            if water_key not in water_to_proteins:
                water_to_proteins[water_key] = []   
            water_to_proteins[water_key].append(protein_key)

        # create bridges for waters involved in interactions with 2 or more proteins
        for water_key, proteins in water_to_proteins.items():   
            if len(proteins) >= 2:
                for i, prot1 in enumerate(proteins):
                    for prot2 in proteins[i+1:]:
                        bridge = Interaction(
                            residue1=f"{prot1[0]}-{prot1[1]}",
                            residue2=f"{prot2[0]}-{prot2[1]}",
                            interaction_type='WATER_BRIDGE',
                            frequency=0.0,  # Frequency can be calculated based on presence of both interactions
                            metadata={'water_mediated': True, 'mediating_water': f"{water_key[0]}-{water_key[1]}"}
                        )
                        bridges.append(bridge)  
        self.add_interactions(bridges)
        return bridges
    