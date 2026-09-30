"""Canonical contact-analysis result models."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union
import warnings

import numpy as np
import pandas as pd

from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType


def _retarget_ligand_sites(interactions: List[Interaction], ligand_result: "ContactResult") -> List[Interaction]:
    """Point trajectory contacts at the ligand endpoint used by a SAPT result.

    Clustered water contacts take the chain from the topology. The ligand
    analyzer uses the chain given to ``to_contact_result``. Those only form
    one graph node when the endpoint identity matches.
    """
    from dataclasses import replace

    if ligand_result.metadata.get("source") != "ligand_analysis":
        return list(interactions)
    ligand_name = str(ligand_result.metadata.get("ligand_name") or "")
    ligand = None
    for interaction in ligand_result.interactions:
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            if ligand_name and endpoint.name.upper() == ligand_name.upper():
                ligand = endpoint
                break
        if ligand is not None:
            break
    if ligand is None:
        return list(interactions)
    # Trajectory contacts do not know which ligand atom they touch. Keep the
    # residue identity, and leave the atom unset so they are not all drawn to
    # whichever SAPT contact happened to be first.
    ligand = replace(ligand, atom=None)

    def same_residue(endpoint) -> bool:
        if endpoint.is_water:
            return False
        try:
            same_number = int(endpoint.number) == int(ligand.number)
        except (TypeError, ValueError):
            same_number = endpoint.number == ligand.number
        return same_number and endpoint.name.upper() == ligand.name.upper()

    rewritten = []
    for interaction in interactions:
        updates = {}
        if same_residue(interaction.endpoint1):
            updates["endpoint1"] = ligand
        if same_residue(interaction.endpoint2):
            updates["endpoint2"] = ligand
        rewritten.append(replace(interaction, **updates) if updates else interaction)
    return rewritten


def _present_on_every_frame(interactions: List[Interaction], n_frames: int) -> pd.DataFrame:
    """Score columns for contacts that have no trajectory of their own."""
    columns = [interaction.to_string() for interaction in interactions]
    if n_frames == 0 or not columns:
        return pd.DataFrame(index=range(n_frames), columns=columns)
    return pd.DataFrame(1.0, index=range(n_frames), columns=columns)


@dataclass
class ContactResult:
    """
    Container for contact analysis results.
    
    Supports both single-frame and multi-frame analyses, with either
    discrete (binary) or continuous (sigmoid) scoring.
    
    Attributes:
        interactions: List of detected interactions.
        scores: DataFrame with contact scores (frames x interactions).
        scoring_type: Type of scoring used ('binary' or 'sigmoid').
        source_file: Path to the analyzed structure/trajectory.
        metadata: Additional analysis metadata.
    """
    
    interactions: List[Interaction] = field(default_factory=list)
    scores: Optional[pd.DataFrame] = None
    scoring_type: str = "binary"
    source_file: str = ""
    metadata: Dict = field(default_factory=dict)
    score_channels: Dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scores is not None:
            self.score_channels.setdefault(self.scoring_type, self.scores)
        self.validate()

    @property
    def interaction_index(self) -> Dict[str, Interaction]:
        """Map stable interaction tokens to interactions."""
        return {interaction.key.to_token(): interaction for interaction in self.interactions}

    @property
    def canonical_scores(self) -> Optional[pd.DataFrame]:
        """Return observations indexed by stable interaction tokens."""
        if self.scores is None:
            return None
        if len(self.scores.columns) != len(self.interactions):
            raise ValueError("Score columns must map one-to-one to interactions")
        result = self.scores.copy()
        result.columns = [interaction.key.to_token() for interaction in self.interactions]
        return result

    def add_score_channel(self, name: str, values: pd.DataFrame) -> None:
        """Attach a named per-sample score channel."""
        if values.shape[1] != len(self.interactions):
            raise ValueError("Score channel columns must map one-to-one to interactions")
        channel = values.copy()
        channel.columns = [interaction.key.to_token() for interaction in self.interactions]
        self.score_channels[name] = channel

    def get_score_channel(self, name: Optional[str] = None) -> Optional[pd.DataFrame]:
        if name is None or name == self.scoring_type:
            return self.canonical_scores
        return self.score_channels.get(name)

    def validate(self) -> None:
        keys = [interaction.key for interaction in self.interactions]
        if len(keys) != len(set(keys)):
            raise ValueError("ContactResult contains duplicate interaction identities")
        if self.scores is not None and len(self.scores.columns) != len(self.interactions):
            raise ValueError("Score columns must map one-to-one to interactions")
    
    @property
    def n_interactions(self) -> int:
        """Number of detected interactions."""
        return len(self.interactions)
    
    @property
    def n_frames(self) -> int:
        """Number of frames analyzed."""
        if self.scores is None:
            return 1
        return len(self.scores)  
    
    def get_occupancies(self) -> Dict[str, float]:
        """
        Calculate occupancy (fraction of frames) for each interaction.
        
        For binary scoring: fraction of frames where interaction is present.
        For sigmoid scoring: fraction of frames where score > 0.
        For continuous scoring: returns mean score values.
        
        Returns:
            Dictionary mapping interaction labels to occupancies/scores.
        """
        if self.scores is None:
            return {i.to_string(): 1.0 for i in self.interactions}
        
        occupancies = {}
        for col in self.scores.columns:

            if self.scoring_type == "continuous":
                # For KIF continuous scores, return the mean score directly
                occupancies[col] = float(self.scores[col].mean())
            else: # sigmoid or binary scoring
                occupancies[col] = (self.scores[col] > 0).mean()
        return occupancies
    
    def get_scores_for_contact(
        self,
        res1_num: Optional[int] = None,
        res2_num: Optional[int] = None,
        res1_name: Optional[str] = None,
        res2_name: Optional[str] = None,
        interaction_type: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """
        Get per-frame scores for a specific contact.
        
        Search for a contact by residue numbers and/or names. Returns the
        scores across all frames for that contact.
        
        Args:
            res1_num: Residue number of first residue.
            res2_num: Residue number of second residue.
            res1_name: Three-letter name of first residue (e.g., 'TRP').
            res2_name: Three-letter name of second residue (e.g., 'ARG').
            interaction_type: Type of interaction (e.g., 'hbond', 'hydrophobic').
        
        Returns:
            pandas Series with scores per frame, or None if contact not found.
            
        Examples:
            >>> result = load_kif("contacts.csv")
            >>> # Get scores by residue numbers
            >>> scores = result.get_scores_for_contact(res1_num=3, res2_num=6)
            >>> # Get scores by residue names and numbers
            >>> scores = result.get_scores_for_contact(res1_name='TRP', res1_num=3,
            ...                                        res2_name='ARG', res2_num=6)
            >>> # With interaction type filter
            >>> scores = result.get_scores_for_contact(res1_num=3, res2_num=6,
            ...                                        interaction_type='hbond')
        """
        if self.scores is None or self.scores.empty:
            return None
        
        for idx, interaction in enumerate(self.interactions):
            # Check residue numbers
            if res1_num is not None and interaction.endpoint1.number != res1_num:
                continue
            if res2_num is not None and interaction.endpoint2.number != res2_num:
                continue
            
            # Check residue names (case-insensitive)
            if res1_name is not None and interaction.endpoint1.name.upper() != res1_name.upper():
                continue
            if res2_name is not None and interaction.endpoint2.name.upper() != res2_name.upper():
                continue
            
            # Check interaction type
            if interaction_type is not None:
                if interaction.interaction_type.to_string().lower() != interaction_type.lower():
                    continue
            
            # Found matching contact - return scores
            if idx < len(self.scores.columns):
                return self.scores.iloc[:, idx]
        
        # Try reverse order (res2 <-> res1)
        for idx, interaction in enumerate(self.interactions):
            if res1_num is not None and interaction.endpoint2.number != res1_num:
                continue
            if res2_num is not None and interaction.endpoint1.number != res2_num:
                continue
            if res1_name is not None and interaction.endpoint2.name.upper() != res1_name.upper():
                continue
            if res2_name is not None and interaction.endpoint1.name.upper() != res2_name.upper():
                continue
            if interaction_type is not None:
                if interaction.interaction_type.to_string().lower() != interaction_type.lower():
                    continue
            
            if idx < len(self.scores.columns):
                return self.scores.iloc[:, idx]
        
        return None
    
    def filter_by_occupancy(self, min_occupancy: float = 0.5) -> "ContactResult":
        """Filter interactions by minimum occupancy."""
        occupancies = self.get_occupancies()
        filtered_interactions = [
            i for i in self.interactions
            if occupancies.get(i.to_string(), 0) >= min_occupancy
        ]
        filtered_scores = None
        if self.scores is not None:
            cols_to_keep = [
                col for col in self.scores.columns
                if occupancies.get(col, 0) >= min_occupancy
            ]
            filtered_scores = self.scores[cols_to_keep]
        
        return ContactResult(
            interactions=filtered_interactions,
            scores=filtered_scores,
            scoring_type=self.scoring_type,
            source_file=self.source_file,
            metadata=self.metadata,
        )
    
    def filter_by_type(
        self, 
        interaction_types: List[InteractionType]
    ) -> "ContactResult":
        """Filter interactions by type."""
        filtered_interactions = [
            i for i in self.interactions
            if i.interaction_type in interaction_types
        ]
        filtered_labels = {i.to_string() for i in filtered_interactions}
        
        filtered_scores = None
        if self.scores is not None:
            cols_to_keep = [
                col for col in self.scores.columns
                if col in filtered_labels
            ]
            filtered_scores = self.scores[cols_to_keep]

        return ContactResult(
            interactions=filtered_interactions,
            scores=filtered_scores,
            scoring_type=self.scoring_type,
            source_file=self.source_file,
            metadata=self.metadata,
        )
    
    def merge(
        self,
        other: "ContactResult",
        name: str = "merged",
    ) -> "ContactResult":
        """
        Merge two ContactResults into one.
        
        This is useful for combining protein-protein and protein-ligand contacts
        to create a unified contact network for KIN/KIF analysis.
        
        Args:
            other: Another ContactResult to merge with this one.
            name: Name for the merged result.
            
        Returns:
            New ContactResult containing interactions from both inputs.
            
        Example:
            >>> # Analyze protein-protein contacts
            >>> pp_result = analyzer.analyze("complex.pdb")
            >>> # Analyze protein-ligand contacts
            >>> pl_result = ligand_analyzer.analyze("complex.pdb", "LIG").to_contact_result()
            >>> # Merge for unified analysis
            >>> merged = pp_result.merge(pl_result)
            >>> # Now use in KIN/KIF analysis
            >>> classifier = ClassificationAnalyzer({"bound": merged, "apo": apo_result})
        """
        # Merge interactions. Water-site contacts use the topology chain;
        # ligand SAPT contacts use the chain passed to the ligand analyzer.
        # Attach site edges to that ligand endpoint so they are the same node.
        merged_interactions = _retarget_ligand_sites(self.interactions, other) + list(
            other.interactions
        )
        
        # Merge scores DataFrames if both have them. A result with no score
        # table is a single structure, so those contacts are present on every
        # frame of the other result.
        merged_scores = None
        if self.scores is not None and other.scores is not None:
            if len(self.scores) == len(other.scores):
                merged_scores = pd.concat(
                    [self.scores.reset_index(drop=True), other.scores.reset_index(drop=True)],
                    axis=1,
                )
            else:
                warnings.warn(
                    f"Cannot merge scores: different number of frames "
                    f"({len(self.scores)} vs {len(other.scores)}). "
                    "Scores will be None in merged result."
                )
        elif self.scores is not None:
            merged_scores = pd.concat(
                [
                    self.scores.reset_index(drop=True),
                    _present_on_every_frame(other.interactions, len(self.scores)),
                ],
                axis=1,
            )
        elif other.scores is not None:
            merged_scores = pd.concat(
                [
                    _present_on_every_frame(self.interactions, len(other.scores)),
                    other.scores.reset_index(drop=True),
                ],
                axis=1,
            )
        
        # Merge metadata
        merged_metadata = {
            'merged_from': [
                self.metadata.get('source', self.source_file),
                other.metadata.get('source', other.source_file),
            ],
            'n_interactions_source1': self.n_interactions,
            'n_interactions_source2': other.n_interactions,
            **self.metadata,
        }
        
        return ContactResult(
            interactions=merged_interactions,
            scores=merged_scores,
            scoring_type=self.scoring_type,
            source_file=name,
            metadata=merged_metadata,
        )
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert interactions to a summary DataFrame.
        
        Returns DataFrame with columns:
            - contact_id: Unique contact identifier (format: RES1NUM-RES2NUM_type)
            - res1_name, res1_num, res2_name, res2_num: Residue info
            - interaction_type: Type of interaction (hbond, hydrophobic, etc.)
            - res1_part, res2_part: Residue parts involved (mc/sc)
            - distance: Contact distance
            - occupancy: For binary scoring - fraction of frames present
                        For continuous scoring - mean score value
        """
        data = []
        occupancies = self.get_occupancies()

        for idx, interaction in enumerate(self.interactions):
            # Create consistent contact_id for comparison
            contact_id = (
                f"{interaction.endpoint1.name}{interaction.endpoint1.number}-"
                f"{interaction.endpoint2.name}{interaction.endpoint2.number}_"
                f"{interaction.interaction_type.to_string()}"
            )
            
            # Try multiple key formats for occupancy lookup
            # Format 1: interaction.to_string() (standard format)
            # Format 2: DataFrame column format (used by legacy loaders)
            occ_key = interaction.to_string()
            occ = occupancies.get(occ_key)
            if occ is None and self.scores is not None and idx < len(self.scores.columns):
                # Fall back to column-name based lookup
                col_key = self.scores.columns[idx]
                occ = occupancies.get(col_key, 1.0)
            elif occ is None:
                occ = 1.0
            
            data.append({
                "contact_id": contact_id,
                "interaction_key": interaction.key.to_token(),
                "endpoint1_kind": interaction.endpoint1.kind.value,
                "endpoint2_kind": interaction.endpoint2.kind.value,
                "res1_name": interaction.endpoint1.name,
                "res1_num": interaction.endpoint1.number,
                "res2_name": interaction.endpoint2.name,
                "res2_num": interaction.endpoint2.number,
                "interaction_type": interaction.interaction_type.to_string(),
                "res1_part": interaction.endpoint1.part,
                "res2_part": interaction.endpoint2.part,
                "distance": interaction.distance,
                "occupancy": occ,
            })
        
        return pd.DataFrame(data)

    def to_kin_network(self, name: Optional[str] = None) -> "KINNetwork":
        from kinship.contacts.network_convert import to_kin_network
        return to_kin_network(self, name=name)

    def to_watcon_network(self, name: Optional[str] = None) -> "WatConNetwork":
        from kinship.contacts.network_convert import to_watcon_network
        return to_watcon_network(self, name=name)

    def to_kif_network(
        self,
        target_values: Optional[np.ndarray] = None,
        name: Optional[str] = None,
    ) -> "KIFNetwork":
        from kinship.contacts.network_convert import to_kif_network
        return to_kif_network(self, target_values=target_values, name=name)

    def save(
        self,
        filepath: Union[str, Path],
        format: Optional[str] = None,
    ) -> None:
        """
        Save contact result to file for later loading.
        
        Useful for HPC workflows where trajectory analysis can be submitted
        as a job and results loaded later.
        
        Supported formats (auto-detected from extension):
            - .json: Human-readable JSON format
            - .pkl / .pickle: Python pickle format (fastest)
            - .h5 / .hdf5: HDF5 format (best for large trajectories)
        
        Args:
            filepath: Path to output file.
            format: Format to use. If None, auto-detect from extension.
        
        Example:
            >>> result = analyzer.analyze_trajectory("protein.pdb", "traj.dcd")
            >>> result.save("contacts.h5")  # Save for later
        """
        from kinship.contacts import serialization
        serialization.save(self, filepath, format)
    
    @classmethod
    def load(cls, filepath: Union[str, Path], format: Optional[str] = None) -> "ContactResult":
        """
        Load contact result from file.
        
        Args:
            filepath: Path to saved result file.
            format: Format to use. If None, auto-detect from extension.
        
        Returns:
            Loaded ContactResult object.
        
        Example:
            >>> result = ContactResult.load("contacts.h5")
            >>> print(result.n_interactions)
        """
        from kinship.contacts import serialization
        return serialization.load(filepath, format)

@dataclass
class ContactResultCollection:
    results: dict[str, ContactResult]
    prepared_dataset: object = None

    def __getitem__(self, source_id: str) -> ContactResult:
        return self.results[source_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self.results)

    def items(self):
        return self.results.items()


__all__ = ["ContactResult", "ContactResultCollection"]
