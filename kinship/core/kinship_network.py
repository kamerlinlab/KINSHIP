"""Unified network class combining KIN and KIF capabilities."""

from typing import List, Dict, Optional, Any, Union
import numpy as np
import pandas as pd

from kinship.core.interaction_network import InteractionNetwork, Interaction
from kinship.kin.kin_network import KINNetwork
from kinship.kif.kif_network import KIFNetwork


class KINSHIPNetwork:
    """
    Unified network class that combines KIN and KIF capabilities.
    
    This class provides a unified interface for analyzing protein interaction
    networks using both conserved network analysis (KIN) and conformational
    change analysis (KIF) approaches.
    
    Users can choose to use either KIN capabilities, KIF capabilities, or both
    on the same dataset.
    
    Attributes:
        name (str): Name of the network
        kin_network (KINNetwork): KIN analysis component
        kif_network (KIFNetwork): KIF analysis component
        use_kin (bool): Whether to use KIN capabilities
        use_kif (bool): Whether to use KIF capabilities
    """
    
    def __init__(self, 
                 name: str = "KINSHIPNetwork",
                 use_kin: bool = True,
                 use_kif: bool = True):
        """
        Initialize a KINSHIPNetwork.
        
        Args:
            name: Name identifier for this network
            use_kin: Enable KIN (conserved network) analysis
            use_kif: Enable KIF (conformational change) analysis
        """
        if not use_kin and not use_kif:
            raise ValueError("At least one of use_kin or use_kif must be True")
        
        self.name = name
        self.use_kin = use_kin
        self.use_kif = use_kif
        
        # Initialize sub-networks based on configuration
        self.kin_network: Optional[KINNetwork] = None
        self.kif_network: Optional[KIFNetwork] = None
        
        if use_kin:
            self.kin_network = KINNetwork(name=f"{name}_KIN")
        
        if use_kif:
            self.kif_network = KIFNetwork(name=f"{name}_KIF")
        
        self.metadata: Dict[str, Any] = {
            'use_kin': use_kin,
            'use_kif': use_kif,
        }
    
    # KIN-specific methods
    
    def add_structure(self, 
                     structure_id: str, 
                     interactions: List[Interaction]) -> None:
        """
        Add a structure for KIN analysis.
        
        Args:
            structure_id: Identifier for the structure
            interactions: List of interactions in this structure
        
        Raises:
            RuntimeError: If KIN is not enabled
        """
        if not self.use_kin or self.kin_network is None:
            raise RuntimeError("KIN analysis is not enabled for this network")
        
        self.kin_network.add_structure(structure_id, interactions)
    
    def find_conserved_interactions(self, 
                                   min_conservation: Optional[float] = None) -> List[Interaction]:
        """
        Find conserved interactions across structures (KIN).
        
        Args:
            min_conservation: Minimum conservation threshold
        
        Returns:
            List of conserved interactions
        
        Raises:
            RuntimeError: If KIN is not enabled
        """
        if not self.use_kin or self.kin_network is None:
            raise RuntimeError("KIN analysis is not enabled for this network")
        
        return self.kin_network.find_conserved_interactions(min_conservation)
    
    def find_missing_interactions(self, 
                                 target_structure: str,
                                 min_conservation: Optional[float] = None) -> List[Interaction]:
        """
        Find missing conserved interactions in a structure (KIN).
        
        Args:
            target_structure: Structure to check
            min_conservation: Minimum conservation threshold
        
        Returns:
            List of missing interactions
        
        Raises:
            RuntimeError: If KIN is not enabled
        """
        if not self.use_kin or self.kin_network is None:
            raise RuntimeError("KIN analysis is not enabled for this network")
        
        return self.kin_network.find_missing_interactions(target_structure, min_conservation)
    
    def get_similarity_matrix(self) -> pd.DataFrame:
        """
        Get structure similarity matrix (KIN).
        
        Returns:
            DataFrame with pairwise similarities
        
        Raises:
            RuntimeError: If KIN is not enabled
        """
        if not self.use_kin or self.kin_network is None:
            raise RuntimeError("KIN analysis is not enabled for this network")
        
        return self.kin_network.get_similarity_matrix()
    
    # KIF-specific methods
    
    def add_frame_interactions(self, 
                              frame_interactions: List[Interaction],
                              target_value: Any) -> None:
        """
        Add frame interactions for KIF analysis.
        
        Args:
            frame_interactions: Interactions in this frame
            target_value: Target variable value
        
        Raises:
            RuntimeError: If KIF is not enabled
        """
        if not self.use_kif or self.kif_network is None:
            raise RuntimeError("KIF analysis is not enabled for this network")
        
        self.kif_network.add_frame_interactions(frame_interactions, target_value)
    
    def set_target_type(self, target_type: str) -> None:
        """
        Set target variable type for KIF analysis.
        
        Args:
            target_type: Either 'continuous' or 'categorical'
        
        Raises:
            RuntimeError: If KIF is not enabled
        """
        if not self.use_kif or self.kif_network is None:
            raise RuntimeError("KIF analysis is not enabled for this network")
        
        self.kif_network.set_target_type(target_type)
    
    def calculate_importance_scores(self, method: str = "correlation") -> Dict[str, float]:
        """
        Calculate interaction importance scores (KIF).
        
        Args:
            method: Statistical method to use
        
        Returns:
            Dictionary of importance scores
        
        Raises:
            RuntimeError: If KIF is not enabled
        """
        if not self.use_kif or self.kif_network is None:
            raise RuntimeError("KIF analysis is not enabled for this network")
        
        return self.kif_network.calculate_importance_scores(method)
    
    def calculate_residue_importance(self) -> Dict[str, float]:
        """
        Calculate per-residue importance (KIF).
        
        Returns:
            Dictionary of residue importance scores
        
        Raises:
            RuntimeError: If KIF is not enabled
        """
        if not self.use_kif or self.kif_network is None:
            raise RuntimeError("KIF analysis is not enabled for this network")
        
        return self.kif_network.calculate_residue_importance()
    
    def get_top_interactions(self, n: int = 10) -> List:
        """
        Get top N important interactions (KIF).
        
        Args:
            n: Number of interactions to return
        
        Returns:
            List of (interaction_id, score) tuples
        
        Raises:
            RuntimeError: If KIF is not enabled
        """
        if not self.use_kif or self.kif_network is None:
            raise RuntimeError("KIF analysis is not enabled for this network")
        
        return self.kif_network.get_top_interactions(n)
    
    # Combined analysis methods
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform analysis using enabled methods.
        
        Returns:
            Dictionary with analysis results from enabled methods
        """
        results = {
            'name': self.name,
            'use_kin': self.use_kin,
            'use_kif': self.use_kif,
        }
        
        if self.use_kin and self.kin_network is not None:
            results['kin_analysis'] = self.kin_network.analyze()
        
        if self.use_kif and self.kif_network is not None:
            results['kif_analysis'] = self.kif_network.analyze()
        
        return results
    
    def visualize(self, 
                 output_path: str,
                 analysis_type: str = "both",
                 format: str = "pymol",
                 **kwargs) -> None:
        """
        Generate visualization for the network.
        
        Args:
            output_path: Base path for output files
            analysis_type: Which analysis to visualize ('kin', 'kif', or 'both')
            format: Output format ('pymol' or 'chimerax')
            **kwargs: Additional visualization parameters
        """
        if analysis_type in ["kin", "both"] and self.use_kin and self.kin_network is not None:
            kin_path = output_path.replace('.py', '_kin.py') if '.py' in output_path else f"{output_path}_kin.py"
            self.kin_network.visualize(kin_path, format=format, **kwargs)
        
        if analysis_type in ["kif", "both"] and self.use_kif and self.kif_network is not None:
            kif_path = output_path.replace('.py', '_kif.py') if '.py' in output_path else f"{output_path}_kif.py"
            self.kif_network.visualize(kif_path, format=format, **kwargs)
    
    def get_network(self, network_type: str) -> Union[KINNetwork, KIFNetwork]:
        """
        Get specific network component.
        
        Args:
            network_type: Either 'kin' or 'kif'
        
        Returns:
            Requested network component
        
        Raises:
            ValueError: If network type is invalid or not enabled
        """
        if network_type.lower() == 'kin':
            if not self.use_kin or self.kin_network is None:
                raise ValueError("KIN network is not enabled")
            return self.kin_network
        elif network_type.lower() == 'kif':
            if not self.use_kif or self.kif_network is None:
                raise ValueError("KIF network is not enabled")
            return self.kif_network
        else:
            raise ValueError(f"Invalid network type: {network_type}. Must be 'kin' or 'kif'")
    
    def __repr__(self) -> str:
        """String representation of the network."""
        components = []
        if self.use_kin:
            components.append("KIN")
        if self.use_kif:
            components.append("KIF")
        
        return (f"KINSHIPNetwork(name='{self.name}', "
                f"components={'+'.join(components)})")
