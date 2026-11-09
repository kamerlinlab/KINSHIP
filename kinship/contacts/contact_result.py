"""Canonical contact-analysis result models."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union
import warnings

import numpy as np
import pandas as pd

from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType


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


def _ligand_water_pair(interaction):
    """Return (ligand endpoint, water endpoint) when one end is an unpinned ligand."""
    from kinship.core.endpoints import MoleculeKind

    ends = (interaction.endpoint1, interaction.endpoint2)
    for index, endpoint in enumerate(ends):
        partner = ends[1 - index]
        if (
            not endpoint.atom
            and endpoint.kind in {MoleculeKind.LIGAND, MoleculeKind.OTHER}
            and partner.is_water
            and partner.coordinate is not None
        ):
            return endpoint, partner
    return None


def _atom_element(atom) -> str:
    element = str(getattr(atom, "element", "") or "").upper()
    if element:
        return element
    name = atom.name.strip().upper()
    return "H" if name.startswith("H") else name[:1]


def _is_hydrogen(atom) -> bool:
    return _atom_element(atom) == "H"


def _is_hbond_heavy(atom) -> bool:
    """Donor or acceptor heavy atom. Carbon is not one."""
    return _atom_element(atom) in {"N", "O", "F", "S"}


def _residue_group(universe, endpoint):
    """All atoms of one residue, hydrogens included. Names match in either case."""
    name = str(endpoint.name)
    names = " ".join(dict.fromkeys((name, name.upper(), name.lower())))
    selection = universe.select_atoms(f"resname {names} and resid {endpoint.number}")
    if len(selection) == 0:
        from kinship.contacts.selections import protein_selection

        selection = universe.select_atoms(f"resid {endpoint.number} and not {protein_selection()}")
    return selection


def _heavy_atom_group(universe, endpoint):
    """Heavy atoms of one residue. Residue names are matched in either case."""
    selection = _residue_group(universe, endpoint)
    kept = [atom.index for atom in selection if not _is_hydrogen(atom)]
    if not kept:
        return universe.atoms[[]]
    return universe.atoms[kept]


def _hbond_angle(donor, hydrogen, acceptor) -> float:
    first = np.asarray(donor, dtype=float) - np.asarray(hydrogen, dtype=float)
    second = np.asarray(acceptor, dtype=float) - np.asarray(hydrogen, dtype=float)
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom == 0.0:
        return 0.0
    cosine = float(np.clip(np.dot(first, second) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _hbond_ligand_names(ligand_atoms, water_atoms) -> set:
    """Ligand donor or acceptor atoms that hydrogen-bond these waters.

    Same geometry as the trajectory H-bond search: donor–acceptor within 3 Å
    and a donor–hydrogen–acceptor angle of at least 150 degrees. The recorded
    atom is that donor or acceptor, which is nitrogen, oxygen, fluorine, or sulfur.
    """
    ligand_h = [atom for atom in ligand_atoms if _is_hydrogen(atom)]
    ligand_heavy = [atom for atom in ligand_atoms if _is_hbond_heavy(atom)]
    water_h = [atom for atom in water_atoms if _is_hydrogen(atom)]
    water_heavy = [atom for atom in water_atoms if _is_hbond_heavy(atom)]
    names = set()

    def acceptors_hit_by(donors, hydrogens, acceptors, record_donor: bool) -> None:
        for hydrogen in hydrogens:
            hydrogen_position = hydrogen.position
            donor = None
            best = 1.2
            for atom in donors:
                distance = float(np.linalg.norm(atom.position - hydrogen_position))
                if 0.01 < distance <= best:
                    best = distance
                    donor = atom
            if donor is None:
                continue
            for acceptor in acceptors:
                span = float(np.linalg.norm(donor.position - acceptor.position))
                if span > 3.0 or span < 0.01:
                    continue
                if _hbond_angle(donor.position, hydrogen_position, acceptor.position) < 150.0:
                    continue
                recorded = donor if record_donor else acceptor
                names.add(recorded.name.strip())

    acceptors_hit_by(water_heavy, water_h, ligand_heavy, record_donor=False)
    acceptors_hit_by(ligand_heavy, ligand_h, water_heavy, record_donor=True)
    return names


def _align_to_first_frame(universe) -> None:
    """Put the current frame into the frame-0 protein frame, matching density sites."""
    from MDAnalysis.analysis.align import rotation_matrix

    from kinship.contacts.selections import protein_selection

    mobile = universe.select_atoms(f"{protein_selection()} and name CA")
    if len(mobile) < 3 or not hasattr(universe, "_kinship_align_reference"):
        return
    reference = universe._kinship_align_reference
    if len(reference) != len(mobile):
        return
    mobile_center = mobile.positions.mean(axis=0)
    reference_center = reference.mean(axis=0)
    universe.atoms.translate(-mobile_center)
    rotation, _rmsd = rotation_matrix(mobile.positions, reference - reference_center)
    universe.atoms.rotate(rotation)
    universe.atoms.translate(reference_center)


def assign_ligand_trajectory_atoms(
    interactions: List[Interaction],
    universe,
    *,
    water_selection: Optional[str] = None,
    stride: int = 1,
    contact_cutoff: float = 6.0,
    site_cutoff: float = 1.5,
) -> List[Interaction]:
    """Draw each water–ligand contact to the ligand atoms that form it.

    A van der Waals contact uses the ligand heavy atom closest to the waters
    in that site on each frame. A hydrogen bond uses the ligand donor or
    acceptor from that hydrogen bond, so the dash is not moved onto a carbon.
    """
    from dataclasses import replace

    from kinship.contacts.constants import DEFAULT_WATER_NAMES
    from kinship.watcon.coordinates import assign_waters_to_sites

    wanted = []
    for index, interaction in enumerate(interactions):
        pair = _ligand_water_pair(interaction)
        if pair is not None:
            wanted.append((index, pair[0], pair[1], interaction.interaction_type))
    if not wanted:
        return list(interactions)

    ligand_groups = {}
    ligand_residues = {}
    for _index, ligand, _water, _kind in wanted:
        key = (str(ligand.name).upper(), ligand.number)
        ligand_groups.setdefault(key, _heavy_atom_group(universe, ligand))
        ligand_residues.setdefault(key, _residue_group(universe, ligand))
    sites = {}
    for _index, _ligand, water, _kind in wanted:
        sites[int(water.number)] = np.asarray(water.coordinate, dtype=float)
    if water_selection is None:
        names = " ".join(sorted(DEFAULT_WATER_NAMES))
        water_selection = f"resname {names} and not name H*"

    frame_indices = list(range(0, len(universe.trajectory), max(1, int(stride))))
    if len(frame_indices) > 1:
        universe.trajectory[0]
        from kinship.contacts.selections import protein_selection

        reference = universe.select_atoms(f"{protein_selection()} and name CA")
        if len(reference) >= 3:
            universe._kinship_align_reference = reference.positions.copy()
        from kinship.core.progress import progress

        progress(f"Assigning ligand atoms across {len(frame_indices)} frames")

    pair_keys = {
        (int(water.number), (str(ligand.name).upper(), ligand.number))
        for _index, ligand, water, _kind in wanted
    }
    hbond_keys = {
        (int(water.number), (str(ligand.name).upper(), ligand.number))
        for _index, ligand, water, kind in wanted
        if kind == InteractionType.HBOND
    }
    counts: Dict[tuple, Dict[str, int]] = {key: {} for key in pair_keys}
    for frame_index in frame_indices:
        universe.trajectory[frame_index]
        _align_to_first_frame(universe)
        waters = universe.select_atoms(water_selection)
        if len(waters) == 0:
            continue
        assignments, _, _ = assign_waters_to_sites(
            waters.positions, sites, site_cutoff
        )
        for site_id, ligand_key in pair_keys:
            site_atoms = waters[assignments == site_id]
            ligand_atoms = ligand_groups.get(ligand_key)
            if len(site_atoms) == 0 or ligand_atoms is None or len(ligand_atoms) == 0:
                continue
            bucket = counts[(site_id, ligand_key)]
            if (site_id, ligand_key) in hbond_keys:
                for name in _hbond_ligand_names(
                    ligand_residues.get(ligand_key, []),
                    site_atoms.residues.atoms,
                ):
                    bucket[name] = bucket.get(name, 0) + 1
                continue
            distances = np.linalg.norm(
                ligand_atoms.positions[:, None, :] - site_atoms.positions[None, :, :],
                axis=2,
            )
            closest = distances.min(axis=1)
            limit = float(closest.min()) + 0.5
            for atom, distance in zip(ligand_atoms, closest):
                if distance <= contact_cutoff and distance <= limit:
                    name = atom.name.strip()
                    bucket[name] = bucket.get(name, 0) + 1

    if hasattr(universe, "_kinship_align_reference"):
        del universe._kinship_align_reference
    if frame_indices:
        universe.trajectory[frame_indices[0]]

    updated = list(interactions)
    for index, ligand, water, _kind in wanted:
        key = (int(water.number), (str(ligand.name).upper(), ligand.number))
        ranked = sorted(counts.get(key, {}).items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            continue
        updated[index] = replace(
            interactions[index],
            metadata={
                **interactions[index].metadata,
                "ligand_atoms": [name for name, _count in ranked],
            },
        )
    return updated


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
        from kinship.core.endpoints import MoleculeKind

        return self._subset(
            index
            for index, interaction in enumerate(self.interactions)
            if MoleculeKind.LIGAND not in (interaction.endpoint1.kind, interaction.endpoint2.kind)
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
            >>> result = analyzer.analyze("protein.pdb", "traj.dcd")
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
