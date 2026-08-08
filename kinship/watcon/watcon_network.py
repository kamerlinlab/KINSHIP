"""WatCon-specific network analysis for water/ion/solvent interactions"""

from typing import List, Dict, Optional, Any, Set, Tuple
import numpy as np
import pandas as pd
from collections import Counter
import logging

from kinship.contacts.contact_analyzer import WATER_SITE_OFFSET
from kinship.core.kinship_network import KINSHIPNetwork
from kinship.core.interaction_network import Interaction
from kinship.contacts.contact_analyzer import ContactAnalyzer, ContactResult, DEFAULT_WATER_NAMES
from kinship.analysis.regression import RegressionAnalyzer
from kinship.watcon.watcon_clustering import WaterCluster, assign_waters_to_sites, cluster_water_coordinates, compute_water_density_sites

logger = logging.getLogger(__name__)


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

        # KIN-style conservation analysis
        self.water_conserved_interactions: Optional[List[Interaction]] = None
        self.water_conservation_scores: Dict[str, float] = {}  # water_id → conservation score
        
        # KIF-style importance scoring
        self.trajectory_result: Optional[ContactResult] = None
        self.trajectory_target_values: Optional[np.ndarray] = None
        self.regression_analyzer: Optional[RegressionAnalyzer] = None
        self.water_importance_scores: Dict[str, float] = {}  # water_id → importance score
        
        # Water clustering metadata
        self.water_clusters: Dict[str, Dict[int, WaterCluster]] = {}  # structure_id → {cluster_id → WaterCluster}
        self.clustering_method: str = "auto"  # "auto" (detect), "density", "hdbscan", "dbscan", "optics"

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
                        method: str = "auto",
                        structure_id: str = "unknown",
                        **kwargs) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict]:
        """
        Cluster water positions with automatic method detection or user-specified method.
        
        Args:
            water_positions: Array of water atom positions (n, 3)
            method: Clustering method - "auto" (detect), "density", "hdbscan", "dbscan", "optics"
            structure_id: Structure identifier (for density-based analysis)
            **kwargs: Additional arguments for clustering function
        
        Returns:
            Tuple of (cluster_labels, cluster_center_dict, metadata)
        """
        # Auto-detect clustering method based on context
        if method == "auto":
            # If we're analyzing a trajectory, use density
            # If single structure, use HDBSCAN
            # This is a heuristic - users can override
            method = "density" if self.trajectory_result else "hdbscan"
            logger.info(f"Auto-detected clustering method: {method}")
        
        if method == 'density':
            # Use density-based clustering (best for trajectories)
            if 'topology' not in kwargs or 'trajectory' not in kwargs:
                logger.warning("Density clustering requested but topology/trajectory not provided. Falling back to HDBSCAN.")
                method = "hdbscan"
            else:
                try:
                    hotspot_coords, density_values = compute_water_density_sites(
                        kwargs.pop('topology'),
                        kwargs.pop('trajectory'),
                        DEFAULT_WATER_NAMES,
                        output_name=f'{structure_id}_density_clusters',
                        **kwargs
                    )
                    cluster_labels, cluster_center_dict, metadata = assign_waters_to_sites(
                        water_positions, 
                        {i: coord for i, coord in enumerate(hotspot_coords)},
                        self.conserved_threshold
                    )
                    return cluster_labels, cluster_center_dict, metadata
                except Exception as e:
                    logger.warning(f"Density clustering failed: {e}. Falling back to HDBSCAN.")
                    method = "hdbscan"
        
        # Use ML-based clustering (HDBSCAN, DBSCAN, OPTICS) for static structures
        cluster_labels, cluster_center_dict, metadata = cluster_water_coordinates(
            water_positions, method, **kwargs
        )
        
        return cluster_labels, cluster_center_dict, metadata
    
    def add_trajectory(self, topology: str, trajectory: str,
                       target_values: np.ndarray,
                       target_type: str = "continuous",
                       water_mode: str = "individual",
                       water_clustering_method: str = "density",
                       **analyze_kwargs) -> None:
        """
        Add interactions from a trajectory with target values for importance scoring (KIF-style).
        
        Args:
            topology: Topology file path
            trajectory: Trajectory file path
            target_values: Array of target values, one per frame (e.g., RMSD values)
            target_type: Type of target - "continuous" (regression) or "categorical" (classification)
            water_mode: "individual" or "clustered"
            water_clustering_method: Clustering method for waters ("auto", "density", "hdbscan", etc.)
            **analyze_kwargs: Additional arguments for ContactAnalyzer.analyze()
        
        Returns:
            None
        """
        if target_type not in ["continuous", "categorical"]:
            raise ValueError("target_type must be 'continuous' or 'categorical'")
        
        # Analyze trajectory with ContactAnalyzer
        self.trajectory_result = self.contact_analyzer.analyze(
            topology, trajectory, fast=True, include_waters=True,
            water_mode=water_mode, **analyze_kwargs
        )
        
        self.trajectory_target_values = target_values
        
        # Validate frame count matches
        if len(self.trajectory_result.scores) != len(target_values):
            raise ValueError(
                f"Number of frames ({len(self.trajectory_result.scores)}) does not match "
                f"number of target values ({len(target_values)})"
            )
        
        # Add interactions to network
        self.add_interactions(self.trajectory_result.interactions)
        self.set_scores(self.trajectory_result.scores, self.trajectory_result.scoring_type)
        
        # Set up regression analyzer for importance scoring
        self.regression_analyzer = RegressionAnalyzer(
            contact_result=self.trajectory_result,
            target_values=target_values,
            scale_features=True
        )
        
        logger.info(f"Trajectory added: {len(self.trajectory_result.scores)} frames, "
                    f"{len(target_values)} target values, scoring_type={self.trajectory_result.scoring_type}")
    
    def calculate_water_importance_scores(self, method: str = "auto",
                                          save_result: bool = False) -> Dict[str, float]:
        """
        Calculate importance scores for waters/water clusters using regression analysis (KIF-style).
        
        Args:
            method: Scoring method - "auto" (choose based on data), "correlation", "mutual_info"
            save_result: Whether to save results to CSV
        
        Returns:
            Dictionary mapping water identifiers to importance scores
            
        Raises:
            ValueError: If no trajectory data has been added
        """
        if self.regression_analyzer is None:
            raise ValueError(
                "No trajectory data available. Call add_trajectory() first with target values."
            )
        
        # Use auto selection
        if method == "auto":
            # Default to mutual info for better non-linear relationship detection
            method = "mutual_info"
        
        # Calculate scores
        if method == "correlation":
            self.regression_analyzer.calc_linear_correlation(save_result=save_result)
            self.water_importance_scores = self.regression_analyzer.linear_correlations
        elif method in ("mutual_info", "mi"):
            self.regression_analyzer.calc_mutual_information(save_result=save_result)
            self.water_importance_scores = self.regression_analyzer.mutual_infos
        else:
            raise ValueError(f"Unknown method: {method}. Use 'correlation' or 'mutual_info'")
        
        logger.info(f"Water importance scores calculated using {method}. "
                    f"Top water: {list(self.water_importance_scores.items())[0] if self.water_importance_scores else 'N/A'}")
        
        return self.water_importance_scores
    
    def find_conserved_water_interactions(self, min_conservation: Optional[float] = None
                                          ) -> List[Interaction]:
        """
        Identify water-mediated interactions conserved across multiple structures (KIN-style).
        
        This method analyzes conservation of water-protein interactions across structures,
        accounting for water position clustering to identify true conservation despite
        different absolute water positions.
        
        Args:
            min_conservation: Minimum conservation fraction (0-1). Default uses self.conserved_threshold
        
        Returns:
            List of conserved interactions with occupancy scores
        """
        if min_conservation is None:
            min_conservation = self.conserved_threshold
        
        if not self.contact_results:
            logger.warning("No structures added yet. Call add_structure() first.")
            return []
        
        # Count water interaction occurrences across structures
        interaction_counts: Dict[tuple, int] = Counter()
        interaction_examples: Dict[tuple, Interaction] = {}
        n_structures = len(self.contact_results)
        
        for structure_id, result in self.contact_results.items():
            seen_in_structure: Set[tuple] = set()
            for interaction in result.interactions:
                # Use water-aware interaction key
                key = self._make_water_interaction_key(interaction)
                if key not in seen_in_structure:
                    interaction_counts[key] += 1
                    interaction_examples[key] = interaction
                    seen_in_structure.add(key)
        
        # Filter by conservation threshold
        conserved = []
        for key, count in interaction_counts.items():
            conservation_score = count / n_structures
            if conservation_score >= min_conservation:
                interaction = interaction_examples[key]
                # Add conservation score as occupancy
                if not hasattr(interaction, 'conservation_score'):
                    interaction.conservation_score = conservation_score
                conserved.append(interaction)
        
        # Sort by conservation score
        conserved.sort(key=lambda x: getattr(x, 'conservation_score', 0), reverse=True)
        self.water_conserved_interactions = conserved
        
        logger.info(f"Found {len(conserved)} conserved water interactions "
                    f"(min_conservation={min_conservation})")
        
        return conserved
    
    def _make_water_interaction_key(self, interaction: Interaction) -> Tuple:
        """
        Create water-aware interaction key that groups similar water interactions.
        
        For water-protein interactions, uses protein residue + interaction type,
        ignoring exact water identity (since water position varies).
        
        Args:
            interaction: Interaction object
        
        Returns:
            Tuple key for grouping similar interactions
        """
        res1_is_water = interaction.res1_residue_type.startswith('water') or \
                        interaction.res1_residue_type in DEFAULT_WATER_NAMES
        res2_is_water = interaction.res2_residue_type.startswith('water') or \
                        interaction.res2_residue_type in DEFAULT_WATER_NAMES
        
        if res1_is_water and not res2_is_water:
            # Water-Protein interaction: key by protein residue + interaction type
            return (interaction.res2_residue_number, interaction.interaction_type, "water")
        elif res2_is_water and not res1_is_water:
            # Protein-Water interaction: key by protein residue + interaction type
            return (interaction.res1_residue_number, interaction.interaction_type, "water")
        else:
            # Non-water or water-water: use standard key
            return interaction.to_key()
    
    def find_conserved_interactions(self, min_conservation: Optional[float] = None) -> List[Interaction]:
        """
        Identify interactions conserved across multiple structures.
        
        For WatConNetwork, this delegates to find_conserved_water_interactions()
        which handles water-mediated interactions properly.
        
        Args:
            min_conservation: Minimum conservation fraction (0-1)
        
        Returns:
            List of conserved interactions
        """
        return self.find_conserved_water_interactions(min_conservation)

    def find_conserved_water_sites(self, min_conservation: Optional[float] = None) -> Dict[int, Dict[str, Any]]:
        """
        Identify water binding sites conserved across structures.
        
        This method clusters water positions in each structure and identifies
        clusters that appear in multiple structures.
        
        Args:
            min_conservation: Minimum conservation fraction (0-1)
        
        Returns:
            Dictionary mapping cluster ID to conservation information
        """
        if min_conservation is None:
            min_conservation = self.conserved_threshold
        
        # This requires having computed water clusters
        if not self.water_clusters:
            logger.warning("No water clusters computed. Call add_structure() with water_clustering_method first.")
            return {}
        
        # Placeholder for full implementation
        logger.info("find_conserved_water_sites() requires full water cluster analysis")
        return {}
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform WatCon analysis on the network

        Returns:
            Dictionary with analysis results including:
            - Base network statistics
            - (...) etc
        """
        results = super().analyze()

        # Add water-specific analysis results
        if self.water_conserved_interactions:
            results['conserved_water_interactions'] = len(self.water_conserved_interactions)
        
        if self.water_importance_scores:
            results['water_importance_scores'] = len(self.water_importance_scores)
        
        if self.water_conservation_scores:
            results['water_conservation_scores'] = len(self.water_conservation_scores)

        return results
    
    def visualize(self, output_path: str, format: str = "pymol", **kwargs) -> None:
        """
        Generate visualization script for water network.
        
        Supports conservation-aware and importance-aware coloring for water interactions.
        
        Args:
            output_path: Path to save visualization script
            format: Output format ('pymol' or 'chimerax')
            **kwargs: Additional parameters:
                - min_conservation: Minimum conservation threshold (0-1)
                - min_importance: Minimum importance threshold (0-1)
                - color_by_conservation: If True, color by conservation score (default False)
                - color_by_importance: If True, color by importance score (default False)
                - color_by_type: If True, color by interaction type (default True)
                - weighted: If True, vary edge thickness by score (default True)
                - min_radius: Minimum dash radius (default 0.05)
                - max_radius: Maximum dash radius (default 0.3)
        
        Example:
            >>> watcon.visualize("water_conserved.pml", 
            ...                  min_conservation=0.8,
            ...                  color_by_conservation=True)
            >>> watcon.visualize("water_important.pml",
            ...                  color_by_importance=True)
        """
        if format.lower() == "pymol":
            self._generate_water_pymol_script(output_path, **kwargs)
        elif format.lower() == "chimerax":
            raise NotImplementedError("ChimeraX visualization for water networks not yet implemented")
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'pymol' or 'chimerax'")

    def _generate_water_pymol_script(self, output_path: str, **kwargs) -> None:
        """
        Generate PyMOL visualization script for water network with conservation/importance coloring.
        """
        from kinship.visualization.pymol_export import export_water_network_to_pymol
        
        min_conservation = kwargs.get('min_conservation')
        min_importance = kwargs.get('min_importance')
        color_by_conservation = kwargs.get('color_by_conservation', False)
        color_by_importance = kwargs.get('color_by_importance', False)
        color_by_type = kwargs.get('color_by_type', True)
        weighted = kwargs.get('weighted', True)
        
        # Collect interactions with scoring
        contacts = []
        
        if color_by_conservation or min_conservation is not None:
            # Use conserved water interactions
            if not self.water_conserved_interactions:
                self.find_conserved_water_interactions(min_conservation)
            
            for interaction in (self.water_conserved_interactions or []):
                contact = self._interaction_to_contact(interaction)
                if min_conservation is None or contact.get('conservation_score', 0) >= min_conservation:
                    contacts.append(contact)
        
        elif color_by_importance or min_importance is not None:
            # Use importance-scored interactions
            if not self.water_importance_scores:
                self.calculate_water_importance_scores()
            
            if self.contact_results:
                for struct_id, result in self.contact_results.items():
                    for interaction in result.interactions:
                        contact = self._interaction_to_contact(interaction)
                        if min_importance is None or contact.get('importance_score', 0) >= min_importance:
                            contacts.append(contact)
        
        else:
            # Use all interactions
            for struct_id, result in self.contact_results.items():
                for interaction in result.interactions:
                    contacts.append(self._interaction_to_contact(interaction))
        
        # Export using water-specific function
        export_water_network_to_pymol(
            contacts=contacts,
            output_path=output_path,
            weighted=weighted,
            color_by_type=color_by_type,
            color_by_conservation=color_by_conservation,
            color_by_importance=color_by_importance,
            **kwargs,
        )

    def _interaction_to_contact(self, interaction) -> Dict[str, Any]:
        """
        Convert Interaction object to contact dict for PyMOL export.
        
        Args:
            interaction: Interaction object from ContactResult
            
        Returns:
            Dict with res1, res2, type, res1_name, res2_name, conservation_score, importance_score
        """
        # Parse residue information from Interaction
        res1_num = interaction.res1_num
        res2_num = interaction.res2_num
        res1_name = interaction.res1_name if hasattr(interaction, 'res1_name') else ''
        res2_name = interaction.res2_name if hasattr(interaction, 'res2_name') else ''
        
        contact = {
            'res1': res1_num,
            'res2': res2_num,
            'res1_num': res1_num,
            'res2_num': res2_num,
            'res1_name': res1_name,
            'res2_name': res2_name,
            'type': interaction.interaction_type if isinstance(interaction.interaction_type, str) 
                   else getattr(interaction.interaction_type, 'name', 'unknown'),
        }
        
        # Add conservation score if available
        if hasattr(interaction, 'conservation_score'):
            contact['conservation_score'] = interaction.conservation_score
        elif hasattr(interaction, 'frequency'):
            contact['conservation_score'] = interaction.frequency
        
        # Add importance score if available
        water_id = f"{res2_num}" if 'HOH' in res2_name.upper() else f"{res1_num}"
        if water_id in self.water_importance_scores:
            contact['importance_score'] = self.water_importance_scores[water_id]
        elif hasattr(interaction, 'importance_score'):
            contact['importance_score'] = interaction.importance_score
        
        return contact