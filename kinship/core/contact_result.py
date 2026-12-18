"""Canonical contact-analysis result models."""

from dataclasses import dataclass, field, replace as dataclass_replace
from pathlib import Path
from typing import Dict, List, Optional, Union
import warnings

import numpy as np
import pandas as pd

from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.core.endpoints import MoleculeKind


# Score channel holding SAPT0 total energies (kcal/mol) of AP-Net contacts.
SAPT_ENERGY_CHANNEL = "sapt_energy"


def _apnet_ligand(result: "ContactResult"):
    """The ligand endpoint of a ``LigandInteractionResult.to_contact_result`` result, or None."""
    if result.metadata.get("source") != "ligand_analysis":
        return None
    ligand_name = str(result.metadata.get("ligand_name") or "").upper()
    for interaction in result.interactions:
        for endpoint in (interaction.endpoint1, interaction.endpoint2):
            if ligand_name and endpoint.name.upper() == ligand_name:
                return endpoint
    return None


def _is_ligand_residue(endpoint, ligand) -> bool:
    if endpoint.is_water:
        return False
    try:
        same_number = int(endpoint.number) == int(ligand.number)
    except (TypeError, ValueError):
        same_number = endpoint.number == ligand.number
    return same_number and endpoint.name.upper() == ligand.name.upper()


def _defer_to_apnet(interactions: List[Interaction], ligand) -> List[Optional[Interaction]]:
    """Geometric contacts as they enter a merge with AP-Net contacts of ``ligand``.

    Contacts between that ligand and a non-water partner become None: the
    AP-Net contacts replace them. Ligand–water and water-site contacts are
    kept and point at the AP-Net ligand endpoint, so the ligand is one node.
    """
    from dataclasses import replace

    # Residue identity only. assign_ligand_trajectory_atoms records the atoms.
    ligand = replace(ligand, atom=None)
    kept: List[Optional[Interaction]] = []
    for interaction in interactions:
        first = _is_ligand_residue(interaction.endpoint1, ligand)
        second = _is_ligand_residue(interaction.endpoint2, ligand)
        if not (first or second):
            kept.append(interaction)
            continue
        partner = interaction.endpoint2 if first else interaction.endpoint1
        if not partner.is_water:
            kept.append(None)
            continue
        updates = {"endpoint1": ligand} if first else {"endpoint2": ligand}
        kept.append(replace(interaction, **updates))
    return kept


def _present_on_every_frame(interactions: List[Interaction], n_frames: int) -> pd.DataFrame:
    """Score columns for contacts that have no trajectory of their own."""
    columns = [interaction.key.to_token() for interaction in interactions]
    if n_frames == 0 or not columns:
        return pd.DataFrame(index=range(n_frames), columns=columns)
    return pd.DataFrame(1.0, index=range(n_frames), columns=columns)


def _merged_energy_channel(merged: "ContactResult", source: "ContactResult", n_rows: int):
    """SAPT energies of ``source`` laid out over ``merged``'s contacts; NaN elsewhere."""
    channel = source.score_channels.get(SAPT_ENERGY_CHANNEL)
    if channel is None:
        return None
    if len(channel) == 1 and n_rows > 1:
        channel = pd.concat([channel] * n_rows, ignore_index=True)
    if len(channel) != n_rows:
        return None
    channel = channel.reset_index(drop=True)
    columns = [interaction.key.to_token() for interaction in merged.interactions]
    return pd.DataFrame(
        {column: channel[column] if column in channel else np.nan for column in columns},
        index=range(n_rows),
    )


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
        # Channel columns follow the contacts by position; name them by the
        # current tokens, which change when an endpoint is relabelled.
        tokens = None
        for name, channel in list(self.score_channels.items()):
            if name == self.scoring_type or channel.shape[1] != len(self.interactions):
                continue
            tokens = tokens or [interaction.key.to_token() for interaction in self.interactions]
            if list(channel.columns) != tokens:
                channel = channel.copy()
                channel.columns = tokens
                self.score_channels[name] = channel
        self.validate()
        if self.scores is not None:
            # Each interaction's occupancy follows the scores, as get_occupancies
            # reports it. Interactions are shared between results (a subset, the
            # frames of one state), so a changed value is set on a copy.
            self.interactions = [
                interaction
                if interaction.occupancy == occupancy
                else dataclass_replace(interaction, occupancy=float(occupancy))
                for interaction, occupancy in zip(self.interactions, self._occupancy_values())
            ]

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
        """Occupancy of each interaction, keyed by its interaction key token.

        With scores, binary and sigmoid scoring give the fraction of frames
        with a score above zero, and continuous scoring (legacy KIF files)
        gives the mean score. A single structure gives each interaction's own
        occupancy, 1.0 unless set. The keys are those of ``canonical_scores``.
        """
        return {interaction.key.to_token(): interaction.occupancy for interaction in self.interactions}
    
    def get_scores_for_contact(
        self,
        res1_num: Optional[int] = None,
        res2_num: Optional[int] = None,
        res1_name: Optional[str] = None,
        res2_name: Optional[str] = None,
        interaction_type: Optional[str] = None,
        res1_part: Optional[str] = None,
        res2_part: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """
        Get per-frame scores for a specific contact.
        
        Search for a contact by residue numbers, names, and/or parts. Returns
        the scores across all frames for that contact. The residue order does
        not matter. When several contacts match, the first is returned with a
        warning that lists them; pass ``interaction_type`` and the parts to
        pick one.
        
        Args:
            res1_num: Residue number of first residue.
            res2_num: Residue number of second residue.
            res1_name: Three-letter name of first residue (e.g., 'TRP').
            res2_name: Three-letter name of second residue (e.g., 'ARG').
            interaction_type: Type of interaction (e.g., 'hbond', 'hydrophobic').
            res1_part: Part of the first residue ('mc', 'sc', 'bb', 'su', 'bs',
                'wc', or 'whole' for a ligand).
            res2_part: Part of the second residue.
        
        Returns:
            pandas Series with scores per frame, or None if contact not found.
            
        Examples:
            >>> result = load_kif("contacts.csv")
            >>> # Get scores by residue numbers
            >>> scores = result.get_scores_for_contact(res1_num=3, res2_num=6)
            >>> # Get scores by residue names and numbers
            >>> scores = result.get_scores_for_contact(res1_name='TRP', res1_num=3,
            ...                                        res2_name='ARG', res2_num=6)
            >>> # With interaction type and parts
            >>> scores = result.get_scores_for_contact(res1_num=3, res2_num=6,
            ...                                        interaction_type='vdw',
            ...                                        res1_part='sc', res2_part='wc')
        """
        if self.scores is None or self.scores.empty:
            return None
        index = self._find_contact(
            res1_num, res2_num, res1_name, res2_name, interaction_type, res1_part, res2_part
        )
        return None if index is None else self.scores.iloc[:, index]

    def _find_contact(
        self,
        res1_num=None,
        res2_num=None,
        res1_name=None,
        res2_name=None,
        interaction_type=None,
        res1_part=None,
        res2_part=None,
    ) -> Optional[int]:
        """Position of the contact matching these fields in either residue order, as in get_scores_for_contact."""
        def matches(endpoint, number, name, part) -> bool:
            return (
                (number is None or endpoint.number == number)
                and (name is None or endpoint.name.upper() == name.upper())
                and (part is None or str(endpoint.part).lower() == part.lower())
            )

        def same_type(interaction) -> bool:
            return (
                interaction_type is None
                or interaction.interaction_type.to_string().lower() == interaction_type.lower()
            )

        first = (res1_num, res1_name, res1_part)
        second = (res2_num, res2_name, res2_part)
        forward = [
            index for index, interaction in enumerate(self.interactions)
            if same_type(interaction)
            and matches(interaction.endpoint1, *first)
            and matches(interaction.endpoint2, *second)
        ]
        reverse = [
            index for index, interaction in enumerate(self.interactions)
            if same_type(interaction)
            and matches(interaction.endpoint2, *first)
            and matches(interaction.endpoint1, *second)
            and index not in forward
        ]
        found = forward + reverse
        if not found:
            return None
        if len(found) > 1:
            listed = "; ".join(self.interactions[index].to_string() for index in found[:10])
            more = f" and {len(found) - 10} more" if len(found) > 10 else ""
            warnings.warn(
                f"{len(found)} contacts match ({listed}{more}); returning the first. "
                "Pass interaction_type, res1_part, and res2_part to pick one.",
                stacklevel=3,
            )
        return found[0]

    def _type_bits(self) -> pd.DataFrame:
        """The ``"types"`` channel (frames x contacts, by token); raises when the result has none."""
        from kinship.core.type_bits import TYPES_CHANNEL

        channel = self.score_channels.get(TYPES_CHANNEL)
        if channel is None or channel.shape[1] != len(self.interactions):
            raise ValueError(
                "This result has no per-frame types channel. Trajectory analyses "
                "record one; single structures and loaded KIN/KIF files do not."
            )
        return channel

    def type_fractions(self, count: str = "top") -> pd.DataFrame:
        """Fraction of each contact's frames for each interaction type.

        One row per contact (indexed by token), one column per type. With
        ``count="top"`` each frame counts once, for its top-priority type
        (``kinship.core.type_bits.TYPE_PRIORITY``), so a row sums to 1. With
        ``count="any"`` every type found on a frame counts.
        """
        from kinship.core.type_bits import TYPE_PRIORITY, type_fractions

        channel = self._type_bits()
        rows = [type_fractions(channel.iloc[:, index].to_numpy(), count) for index in range(channel.shape[1])]
        return pd.DataFrame(
            [[row[kind] for kind in TYPE_PRIORITY] for row in rows],
            index=channel.columns,
            columns=[kind.value for kind in TYPE_PRIORITY],
        )

    def type_timeline(
        self,
        res1_num: Optional[int] = None,
        res2_num: Optional[int] = None,
        res1_name: Optional[str] = None,
        res2_name: Optional[str] = None,
        interaction_type: Optional[str] = None,
        res1_part: Optional[str] = None,
        res2_part: Optional[str] = None,
        all_types: bool = False,
    ) -> Optional[pd.Series]:
        """Per-frame interaction types of one contact, found as in ``get_scores_for_contact``.

        Each frame holds its top-priority type (``"hbond"``, ``"vdw"``, ...),
        or ``""`` where the contact is absent; with ``all_types``, every type
        found on the frame joined by ``"+"`` (``"hbond+hydrophobic"``). The
        frames where the value changes are the transitions. None when no
        contact matches.
        """
        from kinship.core.type_bits import decode_type_bits

        channel = self._type_bits()
        index = self._find_contact(
            res1_num, res2_num, res1_name, res2_name, interaction_type, res1_part, res2_part
        )
        if index is None:
            return None
        bits = channel.iloc[:, index]

        def label(value):
            types = decode_type_bits(value)
            if not types:
                return ""
            return "+".join(kind.value for kind in types) if all_types else types[0].value

        return bits.map(label).rename(channel.columns[index])

    def relabel_types(self, ignore_vdw: bool = False) -> "ContactResult":
        """Copy with each contact's type set again from its per-frame types.

        The type is the one that tops the most frames; with ``ignore_vdw``,
        the most common type other than ``vdw`` whenever the contact has one.
        Scores and score channels are kept, under the new contact tokens.
        Parts are kept too: a result does not store the parts of its other
        types, so analyze with ``ignore_vdw_in_label=True`` to get the parts
        of the new label.
        """
        from kinship.core.type_bits import summary_type

        channel = self._type_bits()
        interactions = []
        for index, interaction in enumerate(self.interactions):
            kind = summary_type(channel.iloc[:, index].to_numpy(), ignore_vdw)
            interactions.append(
                interaction
                if kind is None or kind == interaction.interaction_type
                else dataclass_replace(interaction, interaction_type=kind)
            )
        tokens = [interaction.key.to_token() for interaction in interactions]
        if len(set(tokens)) != len(tokens):
            raise ValueError(
                "Relabelling would give two contacts the same identity. Relabel a result "
                "with one contact per residue pair (fast, or detailed with merge_types=True)."
            )

        def renamed(frame):
            frame = frame.copy()
            frame.columns = tokens
            return frame

        channels = {
            name: renamed(frame)
            for name, frame in self.score_channels.items()
            if name != self.scoring_type and frame.shape[1] == len(interactions)
        }
        return ContactResult(
            interactions=interactions,
            scores=None if self.scores is None else renamed(self.scores),
            scoring_type=self.scoring_type,
            source_file=self.source_file,
            metadata={**self.metadata, "ignore_vdw_in_label": bool(ignore_vdw)},
            score_channels=channels,
        )
    
    def _occupancy_values(self) -> List[float]:
        """Occupancy of each interaction, by position; see ``get_occupancies``."""
        if self.scores is None:
            return [1.0] * len(self.interactions)
        values = self.scores.to_numpy(dtype=float)
        if self.scoring_type == "continuous":
            return values.mean(axis=0).tolist()
        return (values > 0).mean(axis=0).tolist()

    def _subset(self, indices: List[int]) -> "ContactResult":
        """These interactions, by position, with their score columns and score channels."""
        indices = list(indices)
        channels = {
            name: channel.iloc[:, indices]
            for name, channel in self.score_channels.items()
            if name != self.scoring_type and channel.shape[1] == len(self.interactions)
        }
        return ContactResult(
            interactions=[self.interactions[index] for index in indices],
            scores=None if self.scores is None else self.scores.iloc[:, indices],
            scoring_type=self.scoring_type,
            source_file=self.source_file,
            metadata=dict(self.metadata),
            score_channels=channels,
        )

    def filter_by_occupancy(self, min_occupancy: float = 0.5) -> "ContactResult":
        """Filter interactions by minimum occupancy."""
        occupancies = self._occupancy_values()
        return self._subset(
            index for index, value in enumerate(occupancies) if value >= min_occupancy
        )

    def filter_by_type(
        self,
        interaction_types: List[InteractionType]
    ) -> "ContactResult":
        """Filter interactions by type."""
        wanted = set(interaction_types)
        return self._subset(
            index
            for index, interaction in enumerate(self.interactions)
            if interaction.interaction_type in wanted
        )

    def without_ligands(self) -> "ContactResult":
        """Copy without contacts that involve a named ligand.

        Score columns and score channels follow their contacts, so one
        analysis can be compared with and without its ligands.
        """
        return self._subset(
            index
            for index, interaction in enumerate(self.interactions)
            if MoleculeKind.LIGAND not in (interaction.endpoint1.kind, interaction.endpoint2.kind)
        )

    def water_contacts(self) -> "ContactResult":
        """Copy with only contacts that involve a water or water site.

        Score columns and score channels follow their contacts.
        """
        return self._subset(
            index
            for index, interaction in enumerate(self.interactions)
            if interaction.endpoint1.is_water or interaction.endpoint2.is_water
        )

    def merge(
        self,
        other: "ContactResult",
        name: str = "merged",
    ) -> "ContactResult":
        """
        Merge two ContactResults into one.

        Merging geometric contacts with an AP-Net result from
        ``LigandInteractionResult.to_contact_result`` (on either side): the
        AP-Net contacts replace the geometric contacts between that ligand
        and its non-water partners. Ligand–water and water-site contacts are
        kept and attached to the same ligand node. The ``"sapt_energy"``
        channel has the AP-Net energies, NaN for every other contact.

        Args:
            other: Another ContactResult to merge with this one.
            name: Name for the merged result.

        Returns:
            New ContactResult containing interactions from both inputs.

        Example:
            >>> geometric = ContactAnalyzer().analyze("complex.pdb", ligands=["LIG"])
            >>> energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", "LIG")
            >>> merged = geometric.merge(energies.to_contact_result())
        """
        first, second = self, other
        apnet_first = _apnet_ligand(self) is not None and _apnet_ligand(other) is None
        if apnet_first:
            first, second = other, self
        ligand = _apnet_ligand(second)
        if ligand is not None:
            deferred = _defer_to_apnet(first.interactions, ligand)
            kept = [index for index, interaction in enumerate(deferred) if interaction is not None]
            first_interactions = [deferred[index] for index in kept]
            first_scores = None if first.scores is None else first.scores.iloc[:, kept]
        else:
            first_interactions = list(first.interactions)
            first_scores = first.scores
        merged_interactions = first_interactions + list(second.interactions)

        # Merge scores DataFrames if both have them. A result with no score
        # table is a single structure, so those contacts are present on every
        # frame of the other result.
        merged_scores = None
        if first_scores is not None and second.scores is not None:
            if len(first_scores) == len(second.scores):
                merged_scores = pd.concat(
                    [first_scores.reset_index(drop=True), second.scores.reset_index(drop=True)],
                    axis=1,
                )
            else:
                warnings.warn(
                    f"Cannot merge scores: different number of frames "
                    f"({len(first_scores)} vs {len(second.scores)}). "
                    "Scores will be None in merged result."
                )
        elif first_scores is not None:
            merged_scores = pd.concat(
                [
                    first_scores.reset_index(drop=True),
                    _present_on_every_frame(second.interactions, len(first_scores)),
                ],
                axis=1,
            )
        elif second.scores is not None:
            merged_scores = pd.concat(
                [
                    _present_on_every_frame(first_interactions, len(second.scores)),
                    second.scores.reset_index(drop=True),
                ],
                axis=1,
            )

        # Merge metadata
        merged_metadata = {
            'merged_from': [
                first.metadata.get('source', first.source_file),
                second.metadata.get('source', second.source_file),
            ],
            'n_interactions_source1': len(first_interactions),
            'n_interactions_source2': second.n_interactions,
            **first.metadata,
        }

        merged = ContactResult(
            interactions=merged_interactions,
            scores=merged_scores,
            scoring_type=first.scoring_type,
            source_file=name,
            metadata=merged_metadata,
        )
        energies = _merged_energy_channel(
            merged, second, n_rows=1 if merged_scores is None else len(merged_scores)
        )
        if energies is not None:
            merged.add_score_channel(SAPT_ENERGY_CHANNEL, energies)
        return merged

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert interactions to a summary DataFrame.
        
        Returns DataFrame with columns:
            - contact_id: Unique contact identifier (format: RES1NUM-RES2NUM_type)
            - res1_name, res1_num, res2_name, res2_num: Residue info
            - interaction_type: Type of interaction (hbond, hydrophobic, etc.)
            - res1_part, res2_part: Residue parts involved (protein mc/sc, nucleotide bb/su/bs, wc, whole)
            - distance: Contact distance
            - occupancy: For binary scoring - fraction of frames present
                        For continuous scoring - mean score value
        """
        data = []
        for interaction in self.interactions:
            # Create consistent contact_id for comparison
            contact_id = (
                f"{interaction.endpoint1.name}{interaction.endpoint1.number}-"
                f"{interaction.endpoint2.name}{interaction.endpoint2.number}_"
                f"{interaction.interaction_type.to_string()}"
            )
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
                "occupancy": interaction.occupancy,
            })
        
        return pd.DataFrame(data)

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
            >>> result = analyzer.analyze("protein.pdb", "traj.dcd")
            >>> result.save("contacts.h5")  # Save for later
        """
        from kinship.core import serialization  # serialization imports ContactResult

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
        from kinship.core import serialization  # serialization imports ContactResult

        return serialization.load(filepath, format)


__all__ = ["ContactResult"]
