"""
Ligand interaction analyzer for protein-ligand contact analysis.

This module provides the main interface for analyzing protein-ligand
interactions using AP-Net SAPT0 energy decomposition.
"""

import tempfile
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
from collections import defaultdict

from kinship.chemistry.registry import PROTEIN_RESIDUE_NAMES
from kinship.contacts.constants import DEFAULT_WATER_NAMES
from kinship.preparation.prep_topology import (
    assign_chain_ids,
    needs_chain_assignment,
    prepped_pdb_path,
    write_prepped_pdb,
)
from kinship.core.interaction_network import Interaction, InteractionNetwork
from kinship.core.endpoints import Endpoint
from kinship.contacts.interaction_types import InteractionType
from kinship.ligand.apnet_predictor import (
    APNetIgnoredAtomsWarning,
    APNetPredictor,
    AtomPairEnergy,
    MoleculeData,
)
from kinship.ligand.interaction_classifier import (
    InteractionClassifier, 
    SAPTComponents,
    classify_interaction,
)


_Z_TO_ELEMENT = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 12: "Mg", 15: "P", 16: "S"}
_HEAVY_BOND_CUTOFF = 1.35
_APNET_ELEMENTS = ", ".join(APNetPredictor.SUPPORTED_ELEMENTS.values())


def _assign_chains(universe, source_file) -> Optional[str]:
    """Give ``universe`` the chain IDs ContactAnalyzer and WatCon assign.

    When the protein has no chain IDs, they are assigned with the same rule
    and frame 0 is written to ``<source>_prepped.pdb``, whose path is
    returned. Returns None when the file already had chain IDs.
    """
    if not needs_chain_assignment(universe):
        return None
    assign_chain_ids(universe)
    return write_prepped_pdb(universe, prepped_pdb_path(str(source_file)))


def _is_protein_residue(residue) -> bool:
    """A known protein residue name, or any residue with an N, CA, C backbone.

    Decided by residue, not by ATOM/HETATM record: RCSB files write modified
    amino acids (PTR, MSE, CSO) as HETATM, and MDAnalysis writes ions and
    cofactors from a prmtop as ATOM. The backbone test catches modified
    amino acids missing from ``PROTEIN_RESIDUE_NAMES``.
    """
    if residue.resname.strip().upper() in PROTEIN_RESIDUE_NAMES:
        return True
    names = {atom.get_name().strip().upper() for atom in residue}
    return {"N", "CA", "C"} <= names


def _ignored_atom(atom, element: str, residue_id: Optional[str] = None) -> str:
    label = f"{atom.name.strip()} ({element or 'no element'})"
    return f"{residue_id} {label}" if residue_id else label


def _ignored_atoms_report(
    source: str,
    ligand_resname: str,
    ligand_ignored: List[str],
    n_ligand: int,
    protein_ignored: List[str],
) -> str:
    """Banner listing atoms AP-Net left out of the energies."""
    lines = ["", f"AP-Net IGNORED ATOMS in {source}"]
    if ligand_ignored:
        lines.append(
            f"  {len(ligand_ignored)} of {n_ligand} {ligand_resname} atoms: "
            + ", ".join(ligand_ignored)
        )
    if protein_ignored:
        lines.append(
            f"  {len(protein_ignored)} binding-site protein atoms: "
            + ", ".join(protein_ignored)
        )
    lines += [
        f"  AP-Net only models {_APNET_ELEMENTS}. These atoms are missing from every",
        "  SAPT0 energy, contact, and color for this structure. Proceed with caution.",
    ]
    return "\n".join(lines)


def _atom_name(names: Optional[List[str]], index: int) -> Optional[str]:
    if not names or index < 0 or index >= len(names):
        return None
    name = str(names[index]).strip()
    return name or None


def _elements_from_numbers(atomic_numbers) -> List[str]:
    if atomic_numbers is None:
        return []
    return [_Z_TO_ELEMENT.get(int(number), "?") for number in atomic_numbers]


def _bonded_heavy_index(index, pair_element, elements, coordinates):
    """Heavy atom for this index. A hydrogen is replaced by the atom it is bound to."""
    element = str(pair_element).upper()
    if elements is not None and index < len(elements):
        element = str(elements[index]).upper()
    if element != "H":
        return index
    if coordinates is None or elements is None or index >= len(coordinates):
        return None
    origin = np.asarray(coordinates[index], dtype=float)
    best_index = None
    best_distance = _HEAVY_BOND_CUTOFF
    for other, other_element in enumerate(elements):
        if other == index or str(other_element).upper() == "H":
            continue
        if other >= len(coordinates):
            continue
        distance = float(np.linalg.norm(np.asarray(coordinates[other], dtype=float) - origin))
        if distance < best_distance:
            best_index = other
            best_distance = distance
    return best_index


def _element_at(index, elements, fallback: str) -> str:
    if elements is not None and 0 <= index < len(elements):
        return str(elements[index]).upper()
    return str(fallback).upper()


def _contact_heavy_atoms(
    pairs: List[Tuple[int, int]],
    elements_a: List[str],
    elements_b: List[str],
    totals: List[float],
    ligand_atom_names: Optional[List[str]],
    protein_atom_names: Optional[List[str]],
    ligand_elements: Optional[List[str]] = None,
    protein_elements: Optional[List[str]] = None,
    ligand_coordinates=None,
    protein_coordinates=None,
    heavy_elements: Optional[set] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Ligand and protein heavy atoms of the strongest pair in one contact.

    A hydrogen is drawn from the heavy atom it is bound to. ``heavy_elements``
    keeps only pairs whose heavy atoms are both in that set, so an H-bond is
    not drawn from a carbon.
    """
    allowed = {element.upper() for element in heavy_elements} if heavy_elements else None
    ranked = []
    for (ligand_index, protein_index), element_a, element_b, total in zip(
        pairs, elements_a, elements_b, totals
    ):
        ligand_heavy = _bonded_heavy_index(
            ligand_index, element_a, ligand_elements, ligand_coordinates
        )
        protein_heavy = _bonded_heavy_index(
            protein_index, element_b, protein_elements, protein_coordinates
        )
        if ligand_heavy is None or protein_heavy is None:
            continue
        ligand_element = _element_at(ligand_heavy, ligand_elements, element_a)
        protein_element = _element_at(protein_heavy, protein_elements, element_b)
        if allowed is not None and (
            ligand_element not in allowed or protein_element not in allowed
        ):
            continue
        ranked.append((total, ligand_heavy, protein_heavy))
    if not ranked:
        return None, None
    _, ligand_index, protein_index = min(ranked, key=lambda item: item[0])
    return (
        _atom_name(ligand_atom_names, ligand_index),
        _atom_name(protein_atom_names, protein_index),
    )


_SAPT_TERMS = ("elst", "exch", "ind", "disp")


def _sum_sapt(pair_energies, key_of) -> Dict[str, Dict[str, float]]:
    """Summed SAPT0 terms per key; pairs whose key is None are skipped."""
    sums: Dict[str, Dict[str, float]] = {}
    for pair in pair_energies:
        key = key_of(pair)
        if key is None:
            continue
        terms = sums.setdefault(key, dict.fromkeys(_SAPT_TERMS, 0.0))
        for term in _SAPT_TERMS:
            terms[term] += float(getattr(pair, term))
    return sums


def _energy_maps(
    pair_energies, ligand: MoleculeData, protein: MoleculeData, atom_to_residue: Dict[int, str]
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """SAPT0 sums per protein residue and per ligand heavy atom.

    No energy threshold, so repulsive residues are kept. A ligand hydrogen's
    energy goes to the heavy atom it is bound to.
    """
    elements = _elements_from_numbers(ligand.atomic_numbers)
    heavy = [
        _bonded_heavy_index(index, element, elements, ligand.coordinates)
        for index, element in enumerate(elements)
    ]

    def residue_of(pair):
        residue_id = atom_to_residue.get(pair.atom_idx_b)
        if residue_id is None and protein.residue_ids:
            residue_id = protein.residue_ids[pair.atom_idx_b]
        return residue_id

    def ligand_atom_of(pair):
        index = heavy[pair.atom_idx_a] if pair.atom_idx_a < len(heavy) else None
        return None if index is None else _atom_name(ligand.atom_names, index)

    return _sum_sapt(pair_energies, residue_of), _sum_sapt(pair_energies, ligand_atom_of)


@dataclass
class ResidueInteraction:
    """
    Interaction between ligand and a protein residue.
    
    This aggregates atom-pair energies to the residue level.
    """
    residue_id: str  # "ResName-ResNum-Chain"
    interaction_type: InteractionType
    total_energy: float  # Sum of atom-pair energies (kcal/mol)
    elst: float
    exch: float
    ind: float
    disp: float
    n_atom_pairs: int  # Number of contributing atom pairs
    atom_pairs: List[Tuple[int, int]] = field(default_factory=list)  # (ligand_idx, protein_idx)
    distance: float = 0.0  # Minimum distance
    ligand_atom: Optional[str] = None  # Heavy atom on the ligand for this contact
    protein_atom: Optional[str] = None  # Heavy atom on the protein residue
    occupancy: float = 1.0  # Fraction of trajectory frames with this contact
    
    @property
    def energy_per_pair(self) -> float:
        """Average energy per atom pair."""
        if self.n_atom_pairs == 0:
            return 0.0
        return self.total_energy / self.n_atom_pairs


@dataclass
class LigandInteractionResult:
    """
    Result of ligand interaction analysis.
    
    Contains both detailed atom-pair level and aggregated residue-level results.
    """
    ligand_name: str
    protein_name: str
    
    # Residue-level interactions
    residue_interactions: List[ResidueInteraction]
    
    # Total energies
    total_elst: float
    total_exch: float
    total_ind: float
    total_disp: float
    
    # Raw atom-pair data (optional, for detailed analysis)
    atom_pair_energies: Optional[List[AtomPairEnergy]] = None
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Summed SAPT0 terms per residue ("NAME-NUM-CHAIN") and per ligand heavy
    # atom name, without the energy threshold. Used for structure coloring.
    residue_energies: Dict[str, Dict[str, float]] = field(default_factory=dict)
    ligand_atom_energies: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Trajectory only: one row per (frame, residue). See analyze_trajectory.
    frame_energies: Optional[pd.DataFrame] = None
    
    @property
    def total_energy(self) -> float:
        """Total interaction energy."""
        return self.total_elst + self.total_exch + self.total_ind + self.total_disp
    
    def get_interactions_by_type(
        self, 
        interaction_type: InteractionType
    ) -> List[ResidueInteraction]:
        """Get all interactions of a specific type."""
        return [i for i in self.residue_interactions 
                if i.interaction_type == interaction_type]
    
    def get_top_interactions(
        self, 
        n: int = 10, 
        by: str = 'total_energy'
    ) -> List[ResidueInteraction]:
        """Get top N interactions sorted by energy (most attractive first)."""
        return sorted(self.residue_interactions, 
                     key=lambda x: getattr(x, by))[:n]
    
    def to_interaction_network(
        self,
        ligand_residue_id: str = "LIG-1-L",
        min_energy: float = -0.5,
        mode: str = "binary",
    ) -> "InteractionNetwork":
        """
        Convert to KINSHIP InteractionNetwork format.
        
        Args:
            ligand_residue_id: Residue ID to use for ligand
            min_energy: Minimum energy threshold for inclusion
            mode: "binary" (frequency=1 if present) or "continuous" (frequency=normalized energy)
            
        Returns:
            InteractionNetwork object compatible with other KINSHIP modules
        """
        from kinship.core.interaction_network import InteractionNetwork, Interaction
        from kinship.core.endpoints import Endpoint
        
        network = InteractionNetwork(name=f"{self.ligand_name}_{self.protein_name}")
        
        # Find max energy for normalization
        if mode == "continuous":
            min_e = min(i.total_energy for i in self.residue_interactions)
            if min_e >= 0:
                min_e = -1.0  # Avoid division by zero
        
        for res_int in self.residue_interactions:
            if res_int.total_energy > min_energy:
                continue  # Skip weak interactions
            
            # Calculate frequency based on mode
            if mode == "binary":
                frequency = 1.0
            else:
                # Normalize energy to 0-1 range (more negative = higher frequency)
                frequency = min(1.0, abs(res_int.total_energy) / abs(min_e))
            
            ligand_name, ligand_num, ligand_chain = ligand_residue_id.split('-')
            residue_name, residue_num, residue_chain = res_int.residue_id.split('-')
            interaction = Interaction(
                Endpoint.from_residue(ligand_name, int(ligand_num), chain=ligand_chain),
                Endpoint.from_residue(residue_name, int(residue_num), chain=residue_chain),
                res_int.interaction_type,
                distance=res_int.distance,
                occupancy=frequency,
                metadata={
                    'elst': res_int.elst,
                    'exch': res_int.exch,
                    'ind': res_int.ind,
                    'disp': res_int.disp,
                    'n_atom_pairs': res_int.n_atom_pairs,
                    'energy': res_int.total_energy,
                }
            )
            network.add_interaction(interaction)
        
        return network
    
    def visualize(
        self,
        output_path: Union[str, Path],
        components=("elst", "exch", "ind", "disp", "total"),
        scale: float = 5.0,
        ligand_resnum: Optional[int] = None,
        nearby: float = 5.0,
    ) -> Dict[str, Path]:
        """Color the structure by SAPT0 energy, one PyMOL script per component.

        Residues and ligand atoms run from red (``-scale`` kcal/mol,
        attractive) through gray (0) to blue (``+scale``, repulsive), as in
        F-SAPT figures. ``foo.pml`` writes ``visualization/foo_sapt_elst.pml``
        and so on. Load the analyzed PDB, then run one script. The view zooms
        to the ligand and shows residues within ``nearby`` Å as sticks.

        Args:
            output_path: Base path for the scripts.
            components: Any of elst, exch, ind, disp, total.
            scale: Energy (kcal/mol) at full red or blue.
            ligand_resnum: Ligand residue number in the loaded structure.
                Defaults to the one ``analyze_pdb`` found.
            nearby: Residues with an atom this close (Å) to the ligand are
                drawn as sticks; also the zoom margin.

        Returns:
            Script path for each component.
        """
        from kinship.visualization.pymol_export import export_sapt_to_pymol

        residue_ids = self.metadata.get("ligand_residue_ids") or []
        if ligand_resnum is None:
            if len(residue_ids) != 1:
                found = ", ".join(residue_ids) or "none recorded"
                raise ValueError(
                    "Pass ligand_resnum: the ligand residue in the structure is "
                    f"ambiguous ({found})"
                )
            ligand_resnum = int(residue_ids[0].split("-")[1])
        residue_energies = self.residue_energies or {
            ri.residue_id: {"elst": ri.elst, "exch": ri.exch, "ind": ri.ind, "disp": ri.disp}
            for ri in self.residue_interactions
        }
        return export_sapt_to_pymol(
            output_path,
            residue_energies,
            self.ligand_atom_energies,
            self.metadata.get("ligand_resname", self.ligand_name),
            ligand_resnum,
            components=components,
            scale=scale,
            nearby=nearby,
        )

    def summary(self) -> str:
        """Generate a text summary of the analysis."""
        lines = [
            f"Ligand Interaction Analysis: {self.ligand_name} - {self.protein_name}",
            "=" * 60,
        ]
        ignored_ligand = self.metadata.get("ignored_ligand_atoms") or []
        ignored_protein = self.metadata.get("ignored_protein_atoms") or []
        if ignored_ligand or ignored_protein:
            lines += [
                "!" * 60,
                "WARNING: AP-Net ignored atoms it cannot model "
                f"(only {_APNET_ELEMENTS}).",
            ]
            if ignored_ligand:
                lines.append(f"  Ligand:  {', '.join(ignored_ligand)}")
            if ignored_protein:
                lines.append(f"  Protein: {', '.join(ignored_protein)}")
            lines += ["  Energies below leave these atoms out.", "!" * 60]
        excluded = self.metadata.get("excluded_residues") or []
        if excluded:
            lines.append(
                "Not protein, left out of the energies: " + ", ".join(excluded)
            )
        if self.frame_energies is not None:
            lines.append(
                f"Mean over {self.metadata['n_frames']} frames "
                f"(stride {self.metadata['stride']}); absent contacts count as 0."
            )
        lines += [
            f"Total Energy: {self.total_energy:.2f} kcal/mol",
            f"  Electrostatic: {self.total_elst:.2f} kcal/mol",
            f"  Exchange:      {self.total_exch:.2f} kcal/mol",
            f"  Induction:     {self.total_ind:.2f} kcal/mol",
            f"  Dispersion:    {self.total_disp:.2f} kcal/mol",
            "",
            f"Residue Interactions: {len(self.residue_interactions)}",
        ]
        
        # Count by type
        type_counts = defaultdict(int)
        for ri in self.residue_interactions:
            type_counts[ri.interaction_type] += 1
        
        for itype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {itype.to_string():15s}: {count}")
        
        lines.extend([
            "",
            "Top 10 Interactions:",
            "-" * 60,
        ])
        
        for ri in self.get_top_interactions(10):
            lines.append(
                f"  {ri.residue_id:15s} {ri.interaction_type.to_string():12s} "
                f"{ri.total_energy:7.2f} kcal/mol ({ri.n_atom_pairs} pairs)"
                + (f", {ri.occupancy:.0%} of frames" if self.frame_energies is not None else "")
            )
        
        return "\n".join(lines)
    
    def to_contact_result(
        self,
        ligand_resnum: int = 9999,
        ligand_chain: str = "L",
        min_energy: float = -0.5,
    ) -> "ContactResult":
        """
        Convert to ContactResult format for integration with KIN/KIF analysis.
        
        This enables using protein-ligand contacts in:
        - KINNetwork (conservation analysis)
        - RegressionAnalyzer (correlation with CVs)
        - ClassificationAnalyzer (state discrimination)
        - Network operations (subtract, union, intersection)
        
        Args:
            ligand_resnum: Residue number to assign to ligand (default: 9999).
            ligand_chain: Chain ID for ligand (default: "L").
            min_energy: Minimum energy threshold for inclusion (kcal/mol).
                       More negative = stronger interaction. For a
                       trajectory, the mean energy is filtered, and the
                       per-frame scores are 1 where that frame's energy is
                       at or below it.
                       
        Returns:
            ContactResult with ligand interactions as Interaction objects.
            
        Example:
            >>> lig_result = ligand_analyzer.analyze("complex.pdb", "LIG")
            >>> contact_result = lig_result.to_contact_result()
            >>> # Now can merge with protein contacts
            >>> merged = pp_result.merge(contact_result)
            >>> # Or use directly in classification
            >>> classifier = ClassificationAnalyzer({"bound": contact_result, ...})
        """
        from kinship.contacts.contact_result import ContactResult
        from kinship.contacts.detectors.base import Interaction
        from kinship.core.endpoints import Endpoint
        
        interactions = []
        residue_ids = []
        
        for res_int in self.residue_interactions:
            # Skip weak interactions
            if res_int.total_energy > min_energy:
                continue
            
            # Parse residue ID: "ResName-ResNum-Chain"
            parts = res_int.residue_id.split("-")
            if len(parts) >= 3:
                res_name = parts[0]
                res_num = int(parts[1])
                chain = parts[2]
            elif len(parts) == 2:
                res_name = parts[0]
                res_num = int(parts[1])
                chain = "A"
            else:
                res_name = res_int.residue_id
                res_num = 0
                chain = "A"
            
            # Create Interaction
            interaction = Interaction(
                Endpoint.from_residue(
                    self.ligand_name,
                    ligand_resnum,
                    chain=ligand_chain,
                    part="wc",
                    atom=res_int.ligand_atom,
                ),
                Endpoint.from_residue(
                    res_name, res_num, chain=chain, part="sc", atom=res_int.protein_atom
                ),
                res_int.interaction_type,
                distance=res_int.distance,
                metadata={
                    'total_energy': res_int.total_energy,
                    'elst': res_int.elst,
                    'exch': res_int.exch,
                    'ind': res_int.ind,
                    'disp': res_int.disp,
                    'n_atom_pairs': res_int.n_atom_pairs,
                    'source': 'ligand_analysis',
                }
            )
            interactions.append(interaction)
            residue_ids.append(res_int.residue_id)

        scores = None  # Single frame
        if self.frame_energies is not None:
            totals = self.frame_energies.pivot(index="frame", columns="residue", values="total")
            scores = pd.DataFrame(
                {
                    interaction.key.to_token(): (totals[residue_id] <= min_energy).astype(float)
                    for interaction, residue_id in zip(interactions, residue_ids)
                },
                index=totals.index,
            ).reset_index(drop=True)
        
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type="binary",
            source_file=self.metadata.get('source_file', ''),
            metadata={
                'ligand_name': self.ligand_name,
                'protein_name': self.protein_name,
                'total_energy': self.total_energy,
                'n_residue_interactions': len(self.residue_interactions),
                'source': 'ligand_analysis',
            }
        )


def _warn_once_each(caught, skip=None) -> None:
    """Re-issue recorded warnings, one per distinct category and message.

    Each keeps its original file and line, and the active warning filters
    still apply. Warnings of category ``skip`` are dropped.
    """
    shown = set()
    for record in caught:
        if skip is not None and issubclass(record.category, skip):
            continue
        key = (record.category, str(record.message))
        if key in shown:
            continue
        shown.add(key)
        warnings.warn_explicit(record.message, record.category, record.filename, record.lineno)


def _mean_energies(per_frame: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """Mean SAPT0 terms per key over all frames; a key missing from a frame counts as 0."""
    sums: Dict[str, Dict[str, float]] = {}
    for energies in per_frame:
        for key, terms in energies.items():
            total = sums.setdefault(key, dict.fromkeys(_SAPT_TERMS, 0.0))
            for term in _SAPT_TERMS:
                total[term] += terms[term]
    n_frames = len(per_frame)
    return {
        key: {term: value / n_frames for term, value in terms.items()}
        for key, terms in sums.items()
    }


def _most_common(values: pd.Series):
    values = values.dropna()
    return values.mode().iloc[0] if len(values) else None


def _average_frames(
    frames: List[int],
    results: List[LigandInteractionResult],
    energy_threshold: float,
) -> LigandInteractionResult:
    """One LigandInteractionResult of frame means. Absent contacts count as 0."""
    n_frames = len(results)
    residue_energies = _mean_energies([r.residue_energies for r in results])
    zero = dict.fromkeys(_SAPT_TERMS, 0.0)

    # One row per frame and residue, so every mean and spread includes the zeros.
    rows = []
    for frame, result in zip(frames, results):
        contacts = {ri.residue_id: ri for ri in result.residue_interactions}
        for residue_id in residue_energies:
            terms = result.residue_energies.get(residue_id, zero)
            contact = contacts.get(residue_id)
            rows.append({
                "frame": frame,
                "residue": residue_id,
                "interaction_type": contact.interaction_type.to_string() if contact else None,
                "ligand_atom": contact.ligand_atom if contact else None,
                "protein_atom": contact.protein_atom if contact else None,
                "distance": contact.distance if contact else None,
                "n_atom_pairs": contact.n_atom_pairs if contact else 0,
                **terms,
                "total": sum(terms.values()),
            })
    frame_energies = pd.DataFrame(rows)

    interactions = []
    for residue_id, rows_for_residue in frame_energies.groupby("residue", sort=False):
        terms = residue_energies[residue_id]
        total = sum(terms.values())
        # A mean at or below the threshold needs at least one frame below
        # it, so every residue kept here was a contact in some frame.
        if total > energy_threshold:
            continue
        in_contact = rows_for_residue.dropna(subset=["interaction_type"])
        interactions.append(ResidueInteraction(
            residue_id=residue_id,
            interaction_type=InteractionType.from_string(
                _most_common(in_contact["interaction_type"])
            ),
            total_energy=total,
            n_atom_pairs=int(round(rows_for_residue["n_atom_pairs"].mean())),
            distance=float(in_contact["distance"].min()),
            ligand_atom=_most_common(in_contact["ligand_atom"]),
            protein_atom=_most_common(in_contact["protein_atom"]),
            occupancy=len(in_contact) / n_frames,
            **terms,
        ))
    interactions.sort(key=lambda contact: contact.total_energy)

    first = results[0]
    return LigandInteractionResult(
        ligand_name=first.ligand_name,
        protein_name=first.protein_name,
        residue_interactions=interactions,
        total_elst=float(np.mean([r.total_elst for r in results])),
        total_exch=float(np.mean([r.total_exch for r in results])),
        total_ind=float(np.mean([r.total_ind for r in results])),
        total_disp=float(np.mean([r.total_disp for r in results])),
        residue_energies=residue_energies,
        ligand_atom_energies=_mean_energies([r.ligand_atom_energies for r in results]),
        frame_energies=frame_energies,
        metadata={
            "ligand_resname": first.metadata.get("ligand_resname"),
            "ligand_residue_ids": first.metadata.get("ligand_residue_ids"),
            "n_ligand_atoms": first.metadata.get("n_ligand_atoms"),
            "n_frames": n_frames,
            "frames": list(frames),
            "ignored_ligand_atoms": first.metadata.get("ignored_ligand_atoms", []),
            "ignored_protein_atoms": list(dict.fromkeys(
                atom for r in results for atom in r.metadata.get("ignored_protein_atoms", [])
            )),
            "excluded_residues": list(dict.fromkeys(
                residue for r in results for residue in r.metadata.get("excluded_residues", [])
            )),
        },
    )


class LigandInteractionAnalyzer:
    """
    Main analyzer for protein-ligand interactions using AP-Net.
    
    This class provides methods to:
    1. Extract ligand and protein atoms from structure files
    2. Predict atom-pair interaction energies using AP-Net
    3. Classify interactions by type based on SAPT components
    4. Aggregate atom-pair energies to residue-level interactions
    
    Example:
        >>> analyzer = LigandInteractionAnalyzer()
        >>> result = analyzer.analyze_pdb("complex.pdb", ligand_resname="LIG")
        >>> print(result.summary())
        >>> network = result.to_interaction_network()
    """
    
    def __init__(
        self,
        apnet_model_dir: Optional[Union[str, Path]] = None,
        classifier: Optional[InteractionClassifier] = None,
        distance_cutoff: float = 8.0,
        energy_threshold: float = -0.1,
    ):
        """
        Initialize the analyzer.
        
        Args:
            apnet_model_dir: Path to AP-Net models. Defaults to ``AP-Net/models``
                next to the kinship package.
            classifier: Custom interaction classifier (uses default if None)
            distance_cutoff: Maximum distance for interactions (Å)
            energy_threshold: Minimum |energy| to consider as interaction
        """
        self.predictor = APNetPredictor(
            model_dir=apnet_model_dir,
            cutoff=distance_cutoff,
        )
        self.classifier = classifier or InteractionClassifier(
            energy_threshold=energy_threshold,
            distance_cutoff=distance_cutoff,
        )
        self.distance_cutoff = distance_cutoff
        self.energy_threshold = energy_threshold
    
    def _parse_pdb(
        self,
        pdb_path: Union[str, Path],
        ligand_resname: str,
        protein_chain: Optional[str] = None,
        binding_site_radius: float = 10.0,
        ligand_resid: Optional[int] = None,
    ) -> Tuple[MoleculeData, MoleculeData, Dict[int, str]]:
        """
        Parse PDB file to extract ligand and binding site atoms.
        
        Returns:
            Tuple of (ligand_data, protein_data, protein_atom_to_residue_map)
        """
        try:
            from Bio.PDB import PDBParser
        except ImportError:
            raise ImportError(
                "BioPython is required for PDB parsing. "
                "Install with: pip install biopython"
            )
        
        def is_ligand(residue) -> bool:
            # Other copies of the ligand are not protein, so they are left
            # out of molecule B and listed in excluded_residues.
            return residue.resname.strip() == ligand_resname and (
                ligand_resid is None or residue.id[1] == ligand_resid
            )

        # Elements AP-Net can model. Any other atom is left out and reported.
        ELEMENT_TO_Z = {
            symbol.upper(): z for z, symbol in APNetPredictor.SUPPORTED_ELEMENTS.items()
        }
        
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('complex', str(pdb_path))
        model = structure[0]
        
        # Extract ligand atoms
        ligand_coords = []
        ligand_z = []
        ligand_names = []
        ligand_residue_ids = []
        ligand_ignored = []
        ligand_center = None

        for chain in model:
            for residue in chain:
                if is_ligand(residue):
                    residue_id = f"{ligand_resname}-{residue.id[1]}-{chain.id}"
                    for atom in residue:
                        elem = atom.element.strip().upper()
                        if elem in ELEMENT_TO_Z:
                            ligand_coords.append(atom.coord)
                            ligand_z.append(ELEMENT_TO_Z[elem])
                            ligand_names.append(atom.name)
                            ligand_residue_ids.append(residue_id)
                        else:
                            ligand_ignored.append(_ignored_atom(atom, elem))
        
        if not ligand_coords:
            if ligand_ignored:
                raise ValueError(
                    f"No {ligand_resname} atom has an element AP-Net can model "
                    f"({_APNET_ELEMENTS}): {', '.join(ligand_ignored)}"
                )
            raise ValueError(f"No ligand atoms found with resname '{ligand_resname}'")
        
        ligand_coords = np.array(ligand_coords)
        ligand_z = np.array(ligand_z)
        ligand_center = np.mean(ligand_coords, axis=0)
        
        # Extract protein binding site atoms (within radius of ligand)
        protein_coords = []
        protein_z = []
        protein_names = []
        protein_residue_ids = []
        protein_ignored = []
        excluded_residues = []  # Non-protein residues near the ligand
        atom_to_residue = {}  # Map protein atom index to residue ID
        
        for chain in model:
            if protein_chain and chain.id != protein_chain:
                continue
            for residue in chain:
                if is_ligand(residue):
                    continue  # Skip ligand
                # Waters are clustered separately (WCL sites).
                if residue.resname.strip().upper() in DEFAULT_WATER_NAMES:
                    continue
                    
                resname = residue.resname.strip()
                resnum = residue.id[1]
                chain_id = chain.id
                residue_id = f"{resname}-{resnum}-{chain_id}"

                # Only protein goes into AP-Net's second molecule. Ions,
                # cofactors, and other ligands near this one are reported.
                if not _is_protein_residue(residue):
                    near = any(
                        np.min(np.linalg.norm(ligand_coords - atom.coord, axis=1))
                        <= binding_site_radius
                        for atom in residue
                    )
                    if near:
                        excluded_residues.append(residue_id)
                    continue
                
                for atom in residue:
                    elem = atom.element.strip().upper()
                    
                    # Check if within binding site
                    dist_to_ligand = np.min(np.linalg.norm(
                        ligand_coords - atom.coord, axis=1
                    ))
                    if dist_to_ligand > binding_site_radius:
                        continue
                    if elem not in ELEMENT_TO_Z:
                        protein_ignored.append(_ignored_atom(atom, elem, residue_id))
                        continue
                    
                    atom_idx = len(protein_coords)
                    protein_coords.append(atom.coord)
                    protein_z.append(ELEMENT_TO_Z[elem])
                    protein_names.append(atom.name)
                    protein_residue_ids.append(residue_id)
                    atom_to_residue[atom_idx] = residue_id
        
        if not protein_coords:
            raise ValueError(
                f"No protein atoms found within {binding_site_radius}Å of ligand"
            )
        
        protein_coords = np.array(protein_coords)
        protein_z = np.array(protein_z)

        if ligand_ignored or protein_ignored:
            warnings.warn(
                _ignored_atoms_report(
                    str(pdb_path),
                    ligand_resname,
                    ligand_ignored,
                    len(ligand_coords) + len(ligand_ignored),
                    protein_ignored,
                ),
                APNetIgnoredAtomsWarning,
                stacklevel=3,
            )
        
        ligand_data = MoleculeData(
            coordinates=ligand_coords,
            atomic_numbers=ligand_z,
            atom_names=ligand_names,
            residue_ids=ligand_residue_ids,
            ignored_atoms=ligand_ignored,
        )
        
        protein_data = MoleculeData(
            coordinates=protein_coords,
            atomic_numbers=protein_z,
            atom_names=protein_names,
            residue_ids=protein_residue_ids,
            ignored_atoms=protein_ignored,
            excluded_residues=excluded_residues,
        )
        
        return ligand_data, protein_data, atom_to_residue
    
    def analyze_pdb(
        self,
        pdb_path: Union[str, Path],
        ligand_resname: str,
        protein_chain: Optional[str] = None,
        binding_site_radius: float = 10.0,
        ligand_name: Optional[str] = None,
        protein_name: Optional[str] = None,
        keep_atom_pairs: bool = False,
        ligand_resid: Optional[int] = None,
    ) -> LigandInteractionResult:
        """
        Analyze protein-ligand interactions from a PDB file.

        If the protein has no chain IDs, they are assigned as ContactAnalyzer
        and WatCon assign them, written to ``<pdb>_prepped.pdb``, and that
        file is analyzed (``metadata["prepped_pdb"]``).

        Args:
            pdb_path: Path to PDB file containing protein-ligand complex
            ligand_resname: Residue name of the ligand (e.g., "LIG", "ATP")
            protein_chain: Optional chain ID to restrict analysis
            binding_site_radius: Radius around ligand to include protein atoms
            ligand_name: Name for the ligand (defaults to resname)
            protein_name: Name for the protein (defaults to filename)
            keep_atom_pairs: Whether to store raw atom-pair energies
            ligand_resid: Which copy of the ligand to analyze. Every residue
                named ``ligand_resname`` is treated as one ligand if None.
            
        Returns:
            LigandInteractionResult with all interactions
        """
        from MDAnalysis import Universe

        pdb_path = Path(pdb_path)
        ligand_name = ligand_name or ligand_resname
        protein_name = protein_name or pdb_path.stem

        # A PDB without chain IDs gets the ones ContactAnalyzer assigns, so
        # residue IDs match across KINSHIP results. That copy is parsed.
        prepped_pdb = _assign_chains(Universe(str(pdb_path)), pdb_path)
        
        # Parse structure
        ligand_data, protein_data, atom_to_residue = self._parse_pdb(
            prepped_pdb or pdb_path,
            ligand_resname,
            protein_chain,
            binding_site_radius,
            ligand_resid=ligand_resid,
        )
        
        # Predict atom-pair energies
        pair_energies = self.predictor.predict_pairwise_energies(
            ligand_data, protein_data
        )
        
        # Aggregate to residue level
        residue_interactions = self._aggregate_to_residues(
            pair_energies,
            atom_to_residue,
            protein_data.residue_ids,
            ligand_atom_names=ligand_data.atom_names,
            protein_atom_names=protein_data.atom_names,
            ligand_elements=_elements_from_numbers(ligand_data.atomic_numbers),
            protein_elements=_elements_from_numbers(protein_data.atomic_numbers),
            ligand_coordinates=ligand_data.coordinates,
            protein_coordinates=protein_data.coordinates,
        )
        
        residue_energies, ligand_atom_energies = _energy_maps(
            pair_energies, ligand_data, protein_data, atom_to_residue
        )

        # Calculate totals
        total_elst = sum(p.elst for p in pair_energies)
        total_exch = sum(p.exch for p in pair_energies)
        total_ind = sum(p.ind for p in pair_energies)
        total_disp = sum(p.disp for p in pair_energies)
        
        return LigandInteractionResult(
            ligand_name=ligand_name,
            protein_name=protein_name,
            residue_interactions=residue_interactions,
            total_elst=total_elst,
            total_exch=total_exch,
            total_ind=total_ind,
            total_disp=total_disp,
            atom_pair_energies=pair_energies if keep_atom_pairs else None,
            residue_energies=residue_energies,
            ligand_atom_energies=ligand_atom_energies,
            metadata={
                'pdb_path': str(pdb_path),
                'prepped_pdb': prepped_pdb,
                'ligand_resname': ligand_resname,
                'ligand_residue_ids': list(dict.fromkeys(ligand_data.residue_ids)),
                'ignored_ligand_atoms': list(ligand_data.ignored_atoms),
                'ignored_protein_atoms': list(protein_data.ignored_atoms),
                'excluded_residues': list(protein_data.excluded_residues),
                'binding_site_radius': binding_site_radius,
                'n_ligand_atoms': len(ligand_data.atomic_numbers),
                'n_protein_atoms': len(protein_data.atomic_numbers),
            }
        )
    
    def analyze_trajectory(
        self,
        topology: Union[str, Path],
        trajectory: Union[str, Path],
        ligand_resname: str,
        ligand_resid: Optional[int] = None,
        stride: int = 1,
        snapshot_dir: Optional[Union[str, Path]] = None,
        protein_chain: Optional[str] = None,
        binding_site_radius: float = 10.0,
        verbose: bool = True,
    ) -> LigandInteractionResult:
        """
        Average protein-ligand SAPT0 energies over trajectory frames.

        Every ``stride``-th frame (0, stride, 2*stride, ..., as in
        ``ContactAnalyzer.analyze``) is written to a PDB of the whole frame
        without waters, and ``analyze_pdb`` analyzes the ``ligand_resid``
        copy of the ligand. Frames run one after another.

        The result holds means over all analyzed frames. A residue or ligand
        atom with no energy in a frame counts as 0 for that frame. Contacts
        are classified per frame; ``interaction_type``, ``ligand_atom``, and
        ``protein_atom`` are the most common among the frames with the
        contact, and ``occupancy`` is the fraction of frames with it.
        ``frame_energies`` holds one row per frame and residue; its
        ``interaction_type`` is None where the residue is not a contact in
        that frame (no energy, or above the energy threshold).

        Args:
            topology: Topology file MDAnalysis can read (prmtop, gro, pdb, ...).
            trajectory: Trajectory file.
            ligand_resname: Residue name of the ligand.
            ligand_resid: Which copy of the ligand, if there is more than one.
            stride: Analyze every Nth frame.
            snapshot_dir: Keep the frame PDBs here; each can be loaded in
                PyMOL for ``visualize()``. A temporary directory, removed
                afterwards, is used if None.

        If the topology has no chain IDs (a prmtop, for example), they are
        assigned as ContactAnalyzer and WatCon assign them, and frame 0 is
        written to ``<topology>_prepped.pdb``. The snapshots carry the same
        chains. ``metadata["prepped_pdb"]`` is that path, or None.
            protein_chain: Optional chain ID to restrict the protein.
            binding_site_radius: Radius around the ligand to include protein atoms.
            verbose: Print one line per frame.

        Returns:
            LigandInteractionResult of frame means, with ``frame_energies``.
        """
        from MDAnalysis import Universe
        from kinship.core.progress import progress

        universe = Universe(str(topology), str(trajectory))
        # Same chain IDs as ContactAnalyzer and WatCon; snapshots inherit them.
        prepped_pdb = _assign_chains(universe, topology)
        if ligand_resid is None:
            resids = sorted(
                {int(r.resid) for r in universe.select_atoms(f"resname {ligand_resname}").residues}
            )
            if len(resids) != 1:
                raise ValueError(
                    f"Pass ligand_resid: {ligand_resname} residues found: {resids or 'none'}"
                )
            ligand_resid = resids[0]

        # Each snapshot is the whole frame without waters, so it can be
        # loaded on its own. Only ligand_resid is analyzed.
        selection = f"not resname {' '.join(sorted(DEFAULT_WATER_NAMES))}"
        frames = list(range(0, len(universe.trajectory), stride))

        results = []
        # Every frame repeats the same warnings (MDAnalysis PDB writer fields,
        # ignored atoms). They are collected and shown once each, below.
        with warnings.catch_warnings(record=True) as caught, \
                tempfile.TemporaryDirectory() as scratch:
            warnings.simplefilter("always")
            directory = Path(snapshot_dir) if snapshot_dir else Path(scratch)
            directory.mkdir(parents=True, exist_ok=True)
            for count, frame in enumerate(frames, start=1):
                progress(f"Ligand SAPT frame {frame} ({count}/{len(frames)})", verbose=verbose)
                universe.trajectory[frame]
                pdb = directory / f"frame_{frame:06d}.pdb"
                universe.select_atoms(selection).write(str(pdb))
                results.append(self.analyze_pdb(
                    pdb,
                    ligand_resname,
                    protein_chain=protein_chain,
                    binding_site_radius=binding_site_radius,
                    ligand_resid=ligand_resid,
                ))
        _warn_once_each(caught, skip=APNetIgnoredAtomsWarning)

        result = _average_frames(frames, results, self.energy_threshold)
        result.protein_name = Path(trajectory).stem
        result.metadata.update({
            "topology": str(topology),
            "trajectory": str(trajectory),
            "stride": stride,
            "snapshot_dir": str(snapshot_dir) if snapshot_dir else None,
            "prepped_pdb": prepped_pdb,
        })
        ignored_ligand = result.metadata["ignored_ligand_atoms"]
        ignored_protein = result.metadata["ignored_protein_atoms"]
        if ignored_ligand or ignored_protein:
            warnings.warn(
                _ignored_atoms_report(
                    f"{trajectory} ({len(frames)} frames)",
                    ligand_resname,
                    ignored_ligand,
                    result.metadata["n_ligand_atoms"] + len(ignored_ligand),
                    ignored_protein,
                ),
                APNetIgnoredAtomsWarning,
                stacklevel=2,
            )
        return result

    def analyze_molecules(
        self,
        ligand: MoleculeData,
        protein: MoleculeData,
        atom_to_residue: Dict[int, str],
        ligand_name: str = "ligand",
        protein_name: str = "protein",
        keep_atom_pairs: bool = False,
    ) -> LigandInteractionResult:
        """
        Analyze interactions between pre-parsed molecules.
        
        This method is useful when you have coordinates from other sources
        (e.g., MD trajectories, docking results).
        
        Args:
            ligand: Ligand molecule data
            protein: Protein binding site data
            atom_to_residue: Mapping from protein atom index to residue ID
            ligand_name: Name identifier for the ligand
            protein_name: Name identifier for the protein
            keep_atom_pairs: Whether to store raw atom-pair energies
            
        Returns:
            LigandInteractionResult
        """
        # Predict atom-pair energies
        pair_energies = self.predictor.predict_pairwise_energies(ligand, protein)
        
        # Aggregate to residue level
        residue_interactions = self._aggregate_to_residues(
            pair_energies,
            atom_to_residue,
            protein.residue_ids,
            ligand_atom_names=ligand.atom_names,
            protein_atom_names=protein.atom_names,
            ligand_elements=_elements_from_numbers(ligand.atomic_numbers),
            protein_elements=_elements_from_numbers(protein.atomic_numbers),
            ligand_coordinates=ligand.coordinates,
            protein_coordinates=protein.coordinates,
        )
        
        residue_energies, ligand_atom_energies = _energy_maps(
            pair_energies, ligand, protein, atom_to_residue
        )

        # Calculate totals
        total_elst = sum(p.elst for p in pair_energies)
        total_exch = sum(p.exch for p in pair_energies)
        total_ind = sum(p.ind for p in pair_energies)
        total_disp = sum(p.disp for p in pair_energies)
        
        return LigandInteractionResult(
            ligand_name=ligand_name,
            protein_name=protein_name,
            residue_interactions=residue_interactions,
            total_elst=total_elst,
            total_exch=total_exch,
            total_ind=total_ind,
            total_disp=total_disp,
            atom_pair_energies=pair_energies if keep_atom_pairs else None,
            residue_energies=residue_energies,
            ligand_atom_energies=ligand_atom_energies,
            metadata={
                'n_ligand_atoms': len(ligand.atomic_numbers),
                'n_protein_atoms': len(protein.atomic_numbers),
            }
        )
    
    def _aggregate_to_residues(
        self,
        pair_energies: List[AtomPairEnergy],
        atom_to_residue: Dict[int, str],
        residue_ids: List[str],
        ligand_atom_names: Optional[List[str]] = None,
        protein_atom_names: Optional[List[str]] = None,
        ligand_elements: Optional[List[str]] = None,
        protein_elements: Optional[List[str]] = None,
        ligand_coordinates=None,
        protein_coordinates=None,
    ) -> List[ResidueInteraction]:
        """
        Aggregate atom-pair energies to residue-level interactions.
        """
        # Group by residue
        residue_data = defaultdict(lambda: {
            'elst': 0.0, 'exch': 0.0, 'ind': 0.0, 'disp': 0.0,
            'pairs': [], 'distances': [], 'elements_a': [], 'elements_b': [],
            'pair_totals': [],
        })
        
        for pair in pair_energies:
            residue_id = atom_to_residue.get(pair.atom_idx_b)
            if residue_id is None and residue_ids:
                residue_id = residue_ids[pair.atom_idx_b]
            if residue_id is None:
                continue
            
            data = residue_data[residue_id]
            data['elst'] += pair.elst
            data['exch'] += pair.exch
            data['ind'] += pair.ind
            data['disp'] += pair.disp
            data['pairs'].append((pair.atom_idx_a, pair.atom_idx_b))
            data['distances'].append(pair.distance)
            data['elements_a'].append(pair.element_a)
            data['elements_b'].append(pair.element_b)
            data['pair_totals'].append(pair.total)
        
        # Create ResidueInteraction objects
        interactions = []
        for residue_id, data in residue_data.items():
            total_energy = data['elst'] + data['exch'] + data['ind'] + data['disp']
            
            # Skip very weak interactions
            if total_energy > self.energy_threshold:
                continue
            
            # Classify based on dominant pair (smallest energy)
            sapt = SAPTComponents(
                elst=data['elst'],
                exch=data['exch'],
                ind=data['ind'],
                disp=data['disp'],
            )
            
            if len(data['elements_a']) > 0:
                # Get most frequent element pair
                elem_a = max(set(data['elements_a']), key=data['elements_a'].count)
                elem_b = max(set(data['elements_b']), key=data['elements_b'].count)
            else:
                elem_a, elem_b = 'C', 'C'
            
            min_dist = min(data['distances']) if data['distances'] else 999.0
            atom_args = (
                data['pairs'],
                data['elements_a'],
                data['elements_b'],
                data['pair_totals'],
                ligand_atom_names,
                protein_atom_names,
                ligand_elements,
                protein_elements,
                ligand_coordinates,
                protein_coordinates,
            )
            interaction_type = self.classifier.classify_simple(
                sapt, elem_a, elem_b, min_dist
            )
            if interaction_type is None:
                interaction_type = InteractionType.VDW
            if interaction_type == InteractionType.HBOND:
                ligand_atom, protein_atom = _contact_heavy_atoms(
                    *atom_args, heavy_elements={"N", "O", "F", "S"}
                )
                if ligand_atom is None or protein_atom is None:
                    interaction_type = InteractionType.VDW
                    ligand_atom, protein_atom = _contact_heavy_atoms(*atom_args)
            else:
                ligand_atom, protein_atom = _contact_heavy_atoms(*atom_args)
            
            interactions.append(ResidueInteraction(
                residue_id=residue_id,
                interaction_type=interaction_type,
                total_energy=total_energy,
                elst=data['elst'],
                exch=data['exch'],
                ind=data['ind'],
                disp=data['disp'],
                n_atom_pairs=len(data['pairs']),
                atom_pairs=data['pairs'],
                distance=min_dist,
                ligand_atom=ligand_atom,
                protein_atom=protein_atom,
            ))
        
        # Sort by energy (most attractive first)
        interactions.sort(key=lambda x: x.total_energy)
        
        return interactions
