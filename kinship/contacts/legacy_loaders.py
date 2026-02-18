"""
Legacy format loaders for KIN and KIF contact files.

This module provides functions to load contact data from the original
KIN and KIF file formats into KINSHIP's ContactResult structure.
"""

import re
from pathlib import Path
from typing import List, Optional, Tuple, Union
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .interaction_types import InteractionType
from .detectors.base import DetectedInteraction
from .contact_analyzer import ContactResult


# Mapping from legacy interaction type names to InteractionType enum
KIN_TYPE_MAP = {
    'hbond': InteractionType.HBOND,
    'saltbridge': InteractionType.SALT_BRIDGE,
    'hydrophobic': InteractionType.HYDROPHOBIC,
    'pipi': InteractionType.PI_PI,
    'cationpi': InteractionType.CATION_PI,
    'vdw': InteractionType.VDW,
}

KIF_TYPE_MAP = {
    'hbond': InteractionType.HBOND,
    'saltbr': InteractionType.SALT_BRIDGE,
    'hydrophobic': InteractionType.HYDROPHOBIC,
    'pipi': InteractionType.PI_PI,
    'cationpi': InteractionType.CATION_PI,
    'other': InteractionType.VDW,  # KIF uses "Other" for van der Waals
}


def _parse_kin_residue(res_str: str) -> Tuple[str, int]:
    """
    Parse a KIN-style residue string like 'SER1' or 'ARG261'.
    
    Returns:
        Tuple of (residue_name, residue_number)
    """
    # Match 3-letter code followed by number
    match = re.match(r'^([A-Z]{3})(\d+)$', res_str.upper())
    if match:
        return match.group(1), int(match.group(2))
    
    # Try alternative patterns (e.g., single letter codes or non-standard)
    match = re.match(r'^([A-Za-z]+)(\d+)$', res_str)
    if match:
        return match.group(1).upper(), int(match.group(2))
    
    raise ValueError(f"Cannot parse residue string: {res_str}")


def _parse_kif_residue(res_str: str) -> Tuple[str, int]:
    """
    Parse a KIF-style residue string like '3Trp' or '261Arg'.
    
    KIF format has number before residue name.
    
    Returns:
        Tuple of (residue_name, residue_number)
    """
    # Match number followed by residue name
    match = re.match(r'^(\d+)([A-Za-z]+)$', res_str)
    if match:
        return match.group(2).upper(), int(match.group(1))
    
    raise ValueError(f"Cannot parse KIF residue string: {res_str}")


def _parse_residue_parts(parts_str: str) -> Tuple[str, str]:
    """
    Parse residue parts string like 'mc-mc' or 'sc-sc'.
    
    Returns:
        Tuple of (res1_part, res2_part)
    """
    if '-' in parts_str:
        p1, p2 = parts_str.lower().split('-', 1)
        return p1, p2
    return 'unknown', 'unknown'


def _parse_kin_contact_line(line: str) -> Optional[DetectedInteraction]:
    """
    Parse a single KIN contact entry.
    
    Format: "RES1NUM RES2NUM interaction_type residue_parts"
    Example: "SER1 ARG5 hbond mc-mc"
    """
    parts = line.strip().split()
    if len(parts) < 3:
        return None
    
    # Skip header line
    if parts[0].lower() == 'res1':
        return None
    
    try:
        res1_name, res1_num = _parse_kin_residue(parts[0])
        res2_name, res2_num = _parse_kin_residue(parts[1])
        
        int_type_str = parts[2].lower()
        int_type = KIN_TYPE_MAP.get(int_type_str, InteractionType.VDW)
        
        res1_part, res2_part = 'unknown', 'unknown'
        if len(parts) >= 4:
            res1_part, res2_part = _parse_residue_parts(parts[3])
        
        return DetectedInteraction(
            res1_name=res1_name,
            res1_num=res1_num,
            res2_name=res2_name,
            res2_num=res2_num,
            interaction_type=int_type,
            res1_part=res1_part,
            res2_part=res2_part,
            distance=0.0,  # Not available in legacy format
            chain1='A',
            chain2='A',
            occupancy=1.0,  # Binary presence
        )
    except (ValueError, IndexError) as e:
        return None


def _parse_kif_contact_entry(entry: str) -> Optional[DetectedInteraction]:
    """
    Parse a single KIF contact entry.
    
    Format: "NUMRes1 NUMRes2 Type"
    Example: "3Trp 6Arg Hbond"
    """
    parts = entry.strip().split()
    if len(parts) < 3:
        return None
    
    try:
        res1_name, res1_num = _parse_kif_residue(parts[0])
        res2_name, res2_num = _parse_kif_residue(parts[1])
        
        int_type_str = parts[2].lower()
        int_type = KIF_TYPE_MAP.get(int_type_str, InteractionType.VDW)
        
        return DetectedInteraction(
            res1_name=res1_name,
            res1_num=res1_num,
            res2_name=res2_name,
            res2_num=res2_num,
            interaction_type=int_type,
            res1_part='unknown',  # Not provided in KIF format
            res2_part='unknown',
            distance=0.0,
            chain1='A',
            chain2='A',
            occupancy=0.0,  # Will be calculated from scores
        )
    except (ValueError, IndexError):
        return None


def load_kin_pdb(filepath: Union[str, Path]) -> ContactResult:
    """
    Load contacts from a KIN PDB contacts file.
    
    This format is space-separated with one contact per line:
    Res1 Res2 Interaction_Type Residue_Parts
    
    Args:
        filepath: Path to the KIN PDB contacts file
        
    Returns:
        ContactResult with binary scores (1.0 for all contacts)
    """
    filepath = Path(filepath)
    
    interactions = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            interaction = _parse_kin_contact_line(line)
            if interaction is not None:
                interactions.append(interaction)
    
    # Create binary scores DataFrame (1 frame, all contacts present)
    if interactions:
        columns = [
            f"{i.res1_name}{i.res1_num}-{i.res2_name}{i.res2_num}_{i.interaction_type.value}"
            for i in interactions
        ]
        scores_df = pd.DataFrame([[1.0] * len(interactions)], columns=columns)
    else:
        scores_df = pd.DataFrame()
    
    metadata = {
        'source_format': 'kin_pdb',
        'source_file': str(filepath),
        'scoring_type': 'binary',
    }
    
    return ContactResult(
        interactions=interactions,
        scores=scores_df,
        metadata=metadata,
    )


def load_kin_md(filepath: Union[str, Path]) -> ContactResult:
    """
    Load contacts from a KIN MD contacts file.
    
    This format is comma-separated on a single line:
    RES1 RES2 type parts,RES1 RES2 type parts,...
    
    Args:
        filepath: Path to the KIN MD contacts file
        
    Returns:
        ContactResult with binary scores (1.0 for all contacts)
    """
    filepath = Path(filepath)
    
    with open(filepath, 'r') as f:
        content = f.read().strip()
    
    interactions = []
    entries = content.split(',')
    
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        interaction = _parse_kin_contact_line(entry)
        if interaction is not None:
            interactions.append(interaction)
    
    # Create binary scores DataFrame
    if interactions:
        columns = [
            f"{i.res1_name}{i.res1_num}-{i.res2_name}{i.res2_num}_{i.interaction_type.value}"
            for i in interactions
        ]
        scores_df = pd.DataFrame([[1.0] * len(interactions)], columns=columns)
    else:
        scores_df = pd.DataFrame()
    
    metadata = {
        'source_format': 'kin_md',
        'source_file': str(filepath),
        'scoring_type': 'binary',
    }
    
    return ContactResult(
        interactions=interactions,
        scores=scores_df,
        metadata=metadata,
    )


def load_kif(filepath: Union[str, Path]) -> ContactResult:
    """
    Load contacts from a KIF contacts file.
    
    KIF format has contact definitions on the first line (comma-separated),
    followed by continuous scores for each frame on subsequent lines.
    
    Format:
    NUMRes1 NUMRes2 Type,NUMRes1 NUMRes2 Type,...
    score1,score2,score3,...
    score1,score2,score3,...
    ...
    
    Args:
        filepath: Path to the KIF contacts file
        
    Returns:
        ContactResult with continuous scores per frame
    """
    filepath = Path(filepath)
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        return ContactResult(
            interactions=[],
            scores=pd.DataFrame(),
            metadata={'source_format': 'kif', 'source_file': str(filepath)},
        )
    
    # First line contains contact definitions
    contact_defs = lines[0].strip().split(',')
    
    interactions = []
    for entry in contact_defs:
        interaction = _parse_kif_contact_entry(entry.strip())
        if interaction is not None:
            interactions.append(interaction)
    
    # Subsequent lines contain scores per frame
    score_rows = []
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        scores = [float(s) for s in line.split(',')]
        score_rows.append(scores)
    
    # Create scores DataFrame
    if interactions and score_rows:
        columns = [
            f"{i.res1_name}{i.res1_num}-{i.res2_name}{i.res2_num}_{i.interaction_type.value}"
            for i in interactions
        ]
        scores_df = pd.DataFrame(score_rows, columns=columns)
        
        # Calculate occupancy from mean scores
        mean_scores = scores_df.mean()
        for idx, interaction in enumerate(interactions):
            # Normalize score to 0-1 range for occupancy
            # KIF scores can be > 1, so we use a sigmoid-like normalization
            raw_score = mean_scores.iloc[idx]
            # Simple normalization: score / (score + 1) maps [0, inf) to [0, 1)
            interaction.occupancy = raw_score / (raw_score + 1) if raw_score > 0 else 0.0
    else:
        scores_df = pd.DataFrame()
    
    metadata = {
        'source_format': 'kif',
        'source_file': str(filepath),
        'scoring_type': 'continuous',
        'n_frames': len(score_rows),
    }
    
    return ContactResult(
        interactions=interactions,
        scores=scores_df,
        scoring_type='continuous',
        metadata=metadata,
    )


def load_legacy(
    filepath: Union[str, Path],
    format: Optional[str] = None,
) -> ContactResult:
    """
    Load contacts from a legacy KIN or KIF file with auto-detection.
    
    Args:
        filepath: Path to the contacts file
        format: Optional format hint ('kin_pdb', 'kin_md', 'kif').
                If not provided, format will be auto-detected.
    
    Returns:
        ContactResult with appropriate scores
        
    Raises:
        ValueError: If format cannot be determined
    """
    filepath = Path(filepath)
    
    if format is not None:
        format = format.lower()
        if format == 'kin_pdb':
            return load_kin_pdb(filepath)
        elif format == 'kin_md':
            return load_kin_md(filepath)
        elif format == 'kif':
            return load_kif(filepath)
        else:
            raise ValueError(f"Unknown format: {format}")
    
    # Auto-detect format
    suffix = filepath.suffix.lower()
    name = filepath.stem.lower()
    
    # Read first line to help detection
    with open(filepath, 'r') as f:
        first_line = f.readline().strip()
    
    # Check by filename hints first (most reliable for known files)
    if 'kif' in name:
        return load_kif(filepath)
    elif 'kin' in name:
        if 'md' in name:
            return load_kin_md(filepath)
        elif 'pdb' in name:
            return load_kin_pdb(filepath)
    
    # Check for KIF format (number before residue name like "3Trp")
    if re.search(r'\d+[A-Za-z]{3}\s+\d+[A-Za-z]{3}', first_line):
        return load_kif(filepath)
    
    # Check for KIN format (residue name before number like "SER1")
    if first_line.startswith('Res1') or re.search(r'[A-Z]{3}\d+\s+[A-Z]{3}\d+', first_line):
        # Check if comma-separated on single line (MD format)
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        if len(lines) == 1 and ',' in first_line:
            return load_kin_md(filepath)
        else:
            return load_kin_pdb(filepath)
    
    raise ValueError(
        f"Cannot auto-detect format for {filepath}. "
        "Please specify format='kin_pdb', 'kin_md', or 'kif'"
    )
