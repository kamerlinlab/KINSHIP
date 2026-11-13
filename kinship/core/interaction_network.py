"""Base class of every KINSHIP network: contact results, queries, graph metrics and PyMOL output."""

from pathlib import Path
from typing import List, Dict, Optional, Any
import numpy as np
import pandas as pd
import networkx as nx
from kinship.core.contact_result import ContactResult
from kinship.core.interaction import Interaction


def _apply_derived_occupancies(result: ContactResult) -> None:
    """Set each interaction's occupancy from the result's scores."""
    occupancies = result.get_occupancies()
    columns = list(result.scores.columns) if result.scores is not None else []
    for index, interaction in enumerate(result.interactions):
        value = occupancies.get(interaction.to_string())
        if value is None and index < len(columns):
            value = occupancies.get(columns[index])
        if value is not None:
            interaction.occupancy = float(value)


class InteractionNetwork:
    """
    Base class for protein interaction networks.
    
    Holds one ContactResult per source (structure or trajectory) and derives
    the de-duplicated interactions, the score table, occupancies, a NetworkX
    graph, and PyMOL scripts from them. KINNetwork, KIFNetwork, WatConNetwork
    and ProteinPathNetwork extend it.
    
    Attributes:
        name (str): Name of the network
        interactions (List[Interaction]): List of interactions in the network
        metadata (Dict): Additional metadata about the network
    
    Example:
        >>> network = InteractionNetwork("my_network")
        >>> network.add_interaction(interaction)
        >>> df = network.to_dataframe()
    """
    
    def __init__(self, name: str = "InteractionNetwork"):
        """
        Initialize an InteractionNetwork.
        
        Args:
            name: Name identifier for this network
        """
        self.name = name
        self.metadata: Dict[str, Any] = {}
        self._results: Dict[str, ContactResult] = {}
        self._interaction_df: Optional[pd.DataFrame] = None

    @classmethod
    def from_result(cls, result: ContactResult, name: Optional[str] = None):
        """A network holding one ContactResult.

        The network is named after the result's source file unless ``name``
        is given. Each interaction's occupancy is set from the result's scores.
        """
        name = name or (Path(result.source_file).stem if result.source_file else cls.__name__)
        _apply_derived_occupancies(result)
        network = cls(name=name)
        network._add_source(name, result)
        network.metadata.update(
            source_file=result.source_file,
            scoring_type=result.scoring_type,
            n_frames=result.n_frames,
        )
        return network

    def _add_source(self, source_id: str, result: ContactResult) -> None:
        """Attach ``result`` as ``from_result`` does; subclasses that keep more per source override this."""
        self.add_result(source_id, result)

    @property
    def results(self) -> Dict[str, ContactResult]:
        """Canonical per-source contact results owned by this facade."""
        return self._results

    @property
    def interactions(self) -> List[Interaction]:
        """Derived, de-duplicated aggregate interaction view."""
        aggregate: Dict[Any, Interaction] = {}
        for result in self._results.values():
            for interaction in result.interactions:
                aggregate.setdefault(interaction.key, interaction)
        return list(aggregate.values())

    @property
    def scores(self) -> Optional[pd.DataFrame]:
        """Derived observation table across all source results, when available."""
        frames = []
        for source_id, result in self._results.items():
            scores = result.canonical_scores
            if scores is not None:
                frame = scores.copy()
                if len(self._results) > 1:
                    frame.index = pd.MultiIndex.from_product(
                        [[source_id], frame.index], names=["source_id", "sample"]
                    )
                frames.append(frame)
        if not frames:
            return None
        return pd.concat(frames, axis=0, sort=False).fillna(0.0)

    def add_result(
        self,
        source_id: str,
        result: ContactResult,
        *,
        replace: bool = False,
    ) -> ContactResult:
        """Attach a canonical result without copying its interactions or scores."""
        if not source_id:
            raise ValueError("source_id must be non-empty")
        if source_id in self._results and not replace:
            raise ValueError(f"Result for source '{source_id}' already exists")
        result.validate()
        self._results[source_id] = result
        self._interaction_df = None
        return result

    def without_ligands(self) -> "InteractionNetwork":
        """Copy of this network without contacts that involve a named ligand.

        Each result is filtered with ``ContactResult.without_ligands``. The
        rest of the network (alignment, target values, water coordinates) is
        shared with this one; values computed from the old results are
        cleared.
        """
        import copy

        network = copy.copy(self)
        network.metadata = dict(self.metadata)
        network._results = {
            source_id: result.without_ligands() for source_id, result in self._results.items()
        }
        network._interaction_df = None
        network._clear_derived()
        return network

    def _clear_derived(self) -> None:
        """Drop values computed from the results; subclasses with caches extend this."""

    def _manual_source_id(self) -> str:
        return "__manual__"
    
    def add_interaction(self, interaction: Interaction) -> None:
        """
        Add an interaction to the network.
        
        Args:
            interaction: Interaction object to add
        """
        self.add_interactions([interaction])
    
    def add_interactions(self, interactions: List[Interaction]) -> None:
        """
        Add multiple interactions to the network.
        
        Args:
            interactions: List of Interaction objects to add
        """
        source_id = self._manual_source_id()
        existing = self._results.get(source_id)
        combined = list(existing.interactions) if existing is not None else []
        seen = {item.key for item in combined}
        combined.extend(item for item in interactions if item.key not in seen and not seen.add(item.key))
        self._results[source_id] = ContactResult(
            interactions=combined,
            source_file=self.name,
            metadata={"source_id": source_id},
        )
        self._interaction_df = None  # Invalidate cache
    
    def get_interactions(self, 
                        interaction_type: Optional[str] = None,
                        min_frequency: float = 0.0) -> List[Interaction]:
        """
        Get interactions, optionally filtered by type and frequency.
        
        Args:
            interaction_type: Filter by specific interaction type
            min_frequency: Minimum frequency threshold
            
        Returns:
            List of filtered interactions
        """
        filtered = self.interactions

        if interaction_type:
            type_str = interaction_type.to_string() if hasattr(interaction_type, 'to_string') else str(interaction_type)
            filtered = [i for i in filtered if i.interaction_type.to_string() == type_str]
        
        if min_frequency > 0:
            filtered = [i for i in filtered if i.occupancy >= min_frequency]
        
        return filtered
    

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert interactions to a pandas DataFrame.
        
        Returns:
            DataFrame with interaction data
        """
        if self._interaction_df is None:
            data = []
            for interaction in self.interactions:
                data.append({
                    "res1_name": interaction.endpoint1.name,
                    "res1_num": interaction.endpoint1.number,
                    "res2_name": interaction.endpoint2.name,
                    "res2_num": interaction.endpoint2.number,
                    "interaction_type": interaction.interaction_type.to_string(),
                    "res1_part": interaction.endpoint1.part,
                    "res2_part": interaction.endpoint2.part,
                    "distance": interaction.distance,
                    "occupancy": interaction.occupancy,
                })
            self._interaction_df = pd.DataFrame(data)
        
        return self._interaction_df
    
    def get_residues(self) -> List[str]:
        """
        Get list of unique residues involved in interactions.
        
        Returns:
            List of unique residue identifiers
        """
        residues = set()
        for interaction in self.interactions:
            # Create residue identifiers from Interaction fields
            res1_id = interaction.endpoint1.node_id()
            res2_id = interaction.endpoint2.node_id()
            residues.add(res1_id)
            residues.add(res2_id)
        return sorted(list(residues))
    
    def get_residue_contacts(self, residue: str) -> List[Interaction]:
        """
        Get all interactions involving a specific residue.
        
        Args:
            residue: Residue identifier (e.g., "ALA-1-A")
            
        Returns:
            List of interactions involving this residue
        """
        result = []
        for i in self.interactions:
            res1_id = i.endpoint1.node_id()
            res2_id = i.endpoint2.node_id()
            if res1_id == residue or res2_id == residue:
                result.append(i)
        return result
    
    def get_contact_partners(self, residue: str) -> List[str]:
        """
        Get all residues that contact a specific residue.
        
        Args:
            residue: Residue identifier (e.g., "ALA-1-A")
            
        Returns:
            List of partner residue identifiers
        """
        partners = []
        for interaction in self.interactions:
            res1_id = interaction.endpoint1.node_id()
            res2_id = interaction.endpoint2.node_id()
            if res1_id == residue:
                partners.append(res2_id)
            elif res2_id == residue:
                partners.append(res1_id)
        return partners
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform basic analysis on the interaction network.
        
        Returns:
            Dictionary containing:
            - n_interactions: Total number of interactions
            - n_residues: Number of unique residues
            - interaction_types: Count per interaction type
            - mean_frequency: Average interaction frequency
            - connectivity: Average connections per residue
        """
        if not self.interactions:
            return {
                'n_interactions': 0,
                'n_residues': 0,
                'interaction_types': {},
                'mean_frequency': 0.0,
                'connectivity': 0.0,
            }
        
        # Count interaction types
        type_counts: Dict[str, int] = {}
        for interaction in self.interactions:
            t = interaction.interaction_type.to_string()
            type_counts[t] = type_counts.get(t, 0) + 1
        
        # Calculate connectivity
        residues = self.get_residues()
        connectivity = len(self.interactions) * 2 / len(residues) if residues else 0
        
        # Mean frequency (using occupancy)
        mean_freq = sum(i.occupancy for i in self.interactions) / len(self.interactions)
        
        results = {
            'n_interactions': len(self.interactions),
            'n_residues': len(residues),
            'interaction_types': type_counts,
            'mean_frequency': mean_freq,
            'connectivity': connectivity,
        }
        scores = self.scores
        if scores is not None:
            results['scoring_type'] = next(reversed(self._results.values())).scoring_type
            results['n_frames'] = len(scores)
            results['occupancies'] = self.get_occupancies()
        return results

    def get_occupancies(self) -> Dict[str, float]:
        """Occupancy of each interaction, keyed by its label.

        Binary scores give the fraction of frames with the contact; continuous
        scores give the mean score. Without results every interaction is 1.0.
        """
        if not self._results:
            return {interaction.to_string(): 1.0 for interaction in self.interactions}
        occupancies: Dict[str, float] = {}
        for result in self._results.values():
            occupancies.update(result.get_occupancies())
        return occupancies
    
    def to_networkx(self):
        """
        Convert to a NetworkX graph for advanced analysis.
        
        Returns:
            NetworkX Graph object with residues as nodes and interactions as edges.
            
        Raises:
            ImportError: If networkx is not installed.
        """
        G = nx.Graph()
        
        # Add nodes (residues)
        for residue in self.get_residues():
            G.add_node(residue)
        
        # Add edges (interactions)
        for interaction in self.interactions:
            res1_id = interaction.endpoint1.node_id()
            res2_id = interaction.endpoint2.node_id()
            G.add_edge(
                res1_id,
                res2_id,
                interaction_type=interaction.interaction_type.to_string(),
                distance=interaction.distance,
                occupancy=interaction.occupancy,
                weight=interaction.occupancy,  # Also include as weight for graph algorithms
                **{
                    key: value
                    for key, value in interaction.metadata.items()
                    if key not in {"interaction_type", "distance", "occupancy", "weight"}
                },
            )
        
        return G

    def visualize(
        self,
        output_path: str,
        *,
        scores: Optional[Dict] = None,
        residue_scores: Optional[Dict] = None,
        min_score: float = 0.0,
        color_by_type: bool = True,
        score_name: str = "occupancy",
        ligand_color_by: str = "type",
    ) -> List[Path]:
        """Write interaction dashes and residue spheres; see ``write_dual_pymol``.

        Subclasses override this with their own scores and options.
        """
        from kinship.visualization.pymol_export import write_dual_pymol

        return write_dual_pymol(
            output_path,
            interactions=self.interactions,
            scores=scores,
            residue_scores=residue_scores,
            min_score=min_score,
            color_by_type=color_by_type,
            score_name=score_name,
            ligand_color_by=ligand_color_by,
        )

    def get_CPL(
        self,
        calculate_path: str = "all",
        exclude_single_points: bool = False,
    ) -> float:
        """Calculate the average shortest-path length of the network.

        For disconnected graphs, ``calculate_path='all'`` averages the CPL of
        each connected component. Any other value uses the largest component.
        """
        if calculate_path not in {"all", "largest"}:
            raise ValueError("calculate_path must be 'all' or 'largest'")


        graph = self.to_networkx()
        if graph.is_directed():
            graph = graph.to_undirected()

        if graph.number_of_nodes() == 0:
            return 0.0

        if nx.is_connected(graph):
            return float(nx.average_shortest_path_length(graph))

        components = list(nx.connected_components(graph))
        if exclude_single_points:
            components = [component for component in components if len(component) > 1]
        if not components:
            return 0.0

        if calculate_path != "all":
            component = max(components, key=len)
            return float(nx.average_shortest_path_length(graph.subgraph(component)))

        cpls = [
            nx.average_shortest_path_length(graph.subgraph(component))
            for component in components
        ]
        return float(np.mean(cpls))

    def get_shortest_path(
        self,
        source: Optional[str] = None,
        target: Optional[str] = None,
    ) -> List[str]:
        """Return the shortest path between two residue identifiers."""

        graph = self.to_networkx()
        if source is None or target is None:
            raise ValueError("source and target must both be provided")
        return nx.shortest_path(graph, source=source, target=target)

    def get_clustering_coefficient(self) -> Dict[str, float]:
        """Return the clustering coefficient for every residue."""

        return nx.clustering(self.to_networkx())

    def get_entropy(self) -> float:
        """Calculate the Shannon entropy of the network degree distribution."""

        graph = self.to_networkx()
        degrees = list(dict(graph.degree()).values())
        if not degrees:
            return 0.0

        counts = np.bincount(degrees)
        probabilities = counts[counts > 0] / len(degrees)
        return float(-np.sum(probabilities * np.log2(probabilities)))

    def __repr__(self) -> str:
        """String representation of the network."""
        scores = self.scores
        frames = f", frames={len(scores)}" if scores is not None else ""
        return (f"{self.__class__.__name__}(name='{self.name}', "
                f"interactions={len(self.interactions)}{frames})")
    
    def __len__(self) -> int:
        """Return number of interactions."""
        return len(self.interactions)
