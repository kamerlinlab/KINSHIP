"""WatCon-specific network analysis for water/ion/solvent interactions"""

from typing import List, Dict, Optional, Any, Set, Tuple
import numpy as np
import pandas as pd
from collections import Counter

from kinship.contacts.contact_analyzer import WATER_SITE_OFFSET
from kinship.core.kinship_network import KINSHIPNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer, ContactResult, DEFAULT_WATER_NAMES
from kinship.watcon.watcon_clustering import WaterCluster, assign_waters_to_sites, cluster_water_coordinates, compute_water_density_sites


class WatConNetwork(KINSHIPNetwork):
    """
    Network for analyzing water-mediated interactions across trajectories and protein families.

    This class extends KINSHIPNetwork with ideas originally introduced with the WatCon 
    tool.

    Key features:
    - Water conservation analysis across structures
    - Calculate interaction scores involving water molecules
    - Compare water networks across protein structures
    - Modified scoring and network comparison from KINSHIP networks to more 
      effectively account for water

    Inherits from KINSHIPNetwork:
    - Visualization (PyMOL, ChimeraX)
    

    Example:
        >>> watcon = WatConNetwork("ptps")
        ... (add things here)
    """

    def __init__(self, name: str = "WatConNetwork", contact_analyzer_config: Dict=None):
        """
        Initialize a WatConNetwork

        Args:
            name: Name identifier for this network
        """

        super().__init__(name)

        self.structures: Dict[str, List[Interaction]] = {}
        self.contact_analyzer = ContactAnalyzer(**(contact_analyzer_config or {}))
        self.conserved_threshold: float = 0.5 # Fraction needed for conservation
        self.contact_results: Dict[str, ContactResult] = {}

        self.trajectory_result: Optional[ContactResult] = None
        self.trajectory_target_values: Optional[np.ndarray] = None
        self.regression_analyzer: Optional['RegressionAnalyzer'] = None 
        self.water_importance_scores: Optional[Dict[str, float]] = None 

    def add_structure(self, structure_id: str, 
                      interactions: List[Interaction]=None, 
                      topology: str = None,
                      trajectory: Optional[str] = None,
                      water_mode: str='individual',
                      water_clustering_method: Optional[str] = 'hdbscan', 
                      cluster_kwargs: Optional[Dict] = {},
                      **analyze_kwargs) -> None:
        """
        Add interactions from a specific structure either by providing interactions directly or by analyzing a structure with ContactAnalyzer.  
        
        Args:
            structure_id: Identifier for the structure (e.g., PDB ID)
            interactions: List of interactions in this structure
            topology: Topology file for analysis
            trajectory: Trajectory file for analysis (optional)
            water_mode: 'individual' for waters as individual nodes, 'cluster' for clustering positions into virtual residues
            water_clustering_method: Method for clustering water positions ('hdbscan', 'dbcan', 'optics', 'density')
            cluster_kwargs: Additional parameters for clustering method
            **analyze_kwargs: Additional arguments for ContactAnalyzer.analyze()
        """
        if water_mode not in ['individual', 'clustered']:
            raise ValueError("Invalid water_mode. Choose 'individual' or 'clustered'.") 
        

        if interactions is not None:
            self.structures[structure_id] = interactions
        elif topology is not None:
            result = self.contact_analyzer.analyze(topology, trajectory, fast=True, include_waters=True, water_mode=water_mode, **analyze_kwargs)
            self.contact_results[structure_id] = result

            interactions = result.interactions
            self.structures[structure_id] = interactions
            
            # Set scores on the network so occupancies are calculated correctly
            self.set_scores(result.scores, result.scoring_type)

        # Update global interaction list
        #clusters = self._extract_water_clusters_from_result(result, topology, trajectory, structure_id, water_clustering_method)
        #self.water_clusters[structure_id] = clusters
        
        self.add_interactions(interactions)

    def _extract_water_positions(self, universe) -> Tuple[np.ndarray, Dict[int, int]]:
        """Extract water positions from universe"""
        water_names = DEFAULT_WATER_NAMES #Make this generalizable
        wat = universe.select_atoms(f"(resname {' '.join(water_names)}) and name O*")
        water_positions = wat.positions
        water_resids = wat.residues.resids

        water_index_map = {resid: idx for idx, resid in enumerate(water_resids)}
        return water_positions, water_index_map
    
    def _cluster_waters(self, water_positions: np.ndarray, 
                        method: str, 
                        **kwargs) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict]:
        """Cluster water positions"""

        if method == 'density':
            hotspot_coords, density_values = compute_water_density_sites(water_positions, **kwargs)
            cluster_labels, cluster_center_dict, metadata  = assign_waters_to_sites(water_positions, hotspot_coords, self.conserved_threshold) #Currently is ignoring hydrogens  
        else:      
            cluster_labels, cluster_center_dict, metadata = cluster_water_coordinates(water_positions, method, **kwargs)
        
        return cluster_labels, cluster_center_dict, metadata   

    def find_conserved_interactions(self, min_conservation: Optional[float] = None) -> List[Interaction]:
        """
        Identify interactions conserved across multiple structures, ambivalent to water names (uses clustered positions)
        """

        if min_conservation is None:
            min_conservation = self.conserved_threshold

        if not self.structures:
            return []
        
        interaction_counts: Dict[tuple, int] = Counter()
        interaction_examples: Dict[tuple, Interaction] = {}

        #KIN way of doing this, needs to be changed for ambiguous water
        for structure_id, interactions in self.structures.items():
            seen_in_structure: Set[tuple] = set()
            for interaction in interactions:
                key = interaction.to_key()
                if key not in seen_in_structure:
                    interaction_counts[key] += 1
                    interaction_examples[key] = interaction
                    seen_in_structure.add(key)

    def find_conserved_water_sites(self, min_conservation: Optional[float] = None):

        if min_conservation is None:
            min_conservation = self.conserved_threshold
        return None
    
    def _extract_water_clusters_from_result(self, result: ContactResult,
                                            structure_id: str, 
                                            topology: str,
                                            trajectory: Optional[str],
                                            method: str,
                                            cluster_kwargs: Dict) -> Dict[int, WaterCluster]:
        import MDAnalysis as mda
        universe = mda.Universe(topology, trajectory) if trajectory else mda.Universe(topology)
        water_names = {'WAT', 'HOH', 'H2O', 'SOL', 'TIP3', 'TIP4', 'TIP5'} #Generalize!
        water_positions = universe.select_atoms(f"(resname {' '.join([f for f in water_names])} and name O*) and (sphzone 12.0 protein)").positions
        if method == 'density':
            hotspot_coords, density_values = compute_water_density_sites(universe, topology, water_names, output_name=f'{structure_id}_density_clusters')
            cluster_labels, site_centroids, metadata  = assign_waters_to_sites(water_positions, hotspot_coords, self.conserved_threshold) #Currently is ignoring hydrogens

        else:
            cluster_labels, site_centroids_dict, metadata = cluster_water_coordinates(water_positions, method, **cluster_kwargs)
        return cluster_labels, metadata #FIX SO THAT SITE_CENTROIDS AND SITE_CENTROIDS_DICT ARE THE SAME THING

    def analyze(self) -> Dict[str, Any]:
        """
        Perform WatCon analysis on the network

        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - (...) etc
        """
        results = super().analyze()

        #... (add analyses)

        results.update({
            'ADD HERE'
        })

        return results
    
    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """
        Generate visualization script highlighting conserved interactions.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            **kwargs: Additional parameters:
                - min_conservation: Minimum conservation threshold
                - color_by_conservation: Color by conservation level (default True)
        """
        print(kwargs)
        min_conservation = kwargs.get('min_conservation', 0.0)

        # Get conserved interactions
        #conserved = self.find_conserved_interactions(min_conservation)

        # Temporarily set interactions to conserved set for visualization
        #original_interactions = self.interactions
        #self.interactions = conserved


        if format == "pymol":
            self._generate_pymol_script(output_path, min_frequency=min_conservation, **kwargs)

    def _generate_pymol_script(self, output_path: str, **kwargs) -> None:
        """Generate PyMOL visualization script."""
        min_frequency = kwargs.get('min_frequency', 0.0)
        color_by = kwargs.get('color_by', 'type')
        interactions = self.get_interactions(min_frequency=min_frequency)

        # Interaction type colors
        type_colors = {
            'hydrogen_bond': 'cyan',
            'hbond': 'cyan',
            'salt_bridge': 'red',
            'saltbridge': 'red',
            'hydrophobic': 'orange',
            'pi_stacking': 'magenta',
            'pipi': 'magenta',
            'cation_pi': 'purple',
            'cationpi': 'purple',
            'vdw': 'gray',
        }
        
        with open(output_path, 'w') as f:
            f.write("# PyMOL script for interaction network\n")
            f.write(f"# Generated by KINSHIP {self.__class__.__name__}\n")
            f.write(f"# Network: {self.name}\n\n")
            f.write("from pymol import cmd\n\n")
            
            f.write("# Show interactions\n")
            for i, interaction in enumerate(interactions):
                int_type = interaction.interaction_type
                color = type_colors.get(int_type, 'white')

                # Default CA atoms for residues
                atom_name_1 = 'CA'
                atom_name_2 = 'CA'
                res1_num = interaction.res1_num
                res2_num = interaction.res2_num          

                # Handle waters
                if interaction.res1_name == 'WCL' or interaction.res1_name in DEFAULT_WATER_NAMES:
                    atom_name_1 = 'O*'
                    res1_num = interaction.res1_num - WATER_SITE_OFFSET+1000                   
                if interaction.res2_name == 'WCL' or interaction.res2_name in DEFAULT_WATER_NAMES:
                    atom_name_2 = 'O*'
                    res2_num = interaction.res2_num - WATER_SITE_OFFSET+1000

                f.write(f"# {interaction.interaction_type} ({interaction.occupancy:.2f})\n")
                f.write(f"cmd.distance('int_{i+1}', "
                        f"'resi {res1_num} and resname {interaction.res1_name} and name {atom_name_1}', " #ADD CHAINS BACK IN LATER
                        f"'resi {res2_num} and resname {interaction.res2_name} and name {atom_name_2}')\n")
                f.write(f"cmd.color('{color}', 'int_{i+1}')\n")
                # Scale line width by occupancy (0.0→1.0 width, 1.0→5.0 width)
                dash_width = 1.0 + (interaction.occupancy * 4.0)
                f.write(f"cmd.set('dash_width', {dash_width}, 'int_{i+1}')\n")
            
            f.write("\n# Display settings\n")
            f.write("cmd.hide('labels')\n")
            f.write("cmd.set('dash_gap', 0)\n")
            #f.write("cmd.set('dash_width', 2.0)\n")