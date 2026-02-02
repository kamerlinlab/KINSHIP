"""
Serialization utilities for KINSHIP contact analysis results.

Supports saving and loading ContactResult objects to/from various formats:
- JSON: Human-readable, good for interoperability
- Pickle: Fast, Python-native, preserves all data types
- HDF5: Efficient for large trajectories, good for HPC

This module enables HPC workflows where trajectory analysis can be submitted
as a job and results loaded later for further analysis.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Union, TYPE_CHECKING
from datetime import datetime
import warnings

import numpy as np
import pandas as pd

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import DetectedInteraction

if TYPE_CHECKING:
    from kinship.contacts.contact_analyzer import ContactResult


# Version for format compatibility checking
SERIALIZATION_VERSION = "1.0.0"


def _interaction_to_dict(interaction: DetectedInteraction) -> Dict[str, Any]:
    """Convert a DetectedInteraction to a dictionary."""
    return {
        "res1_name": interaction.res1_name,
        "res1_num": interaction.res1_num,
        "res2_name": interaction.res2_name,
        "res2_num": interaction.res2_num,
        "interaction_type": interaction.interaction_type.to_string(),
        "res1_part": interaction.res1_part,
        "res2_part": interaction.res2_part,
        "distance": interaction.distance,
        "occupancy": interaction.occupancy,
        "chain1": interaction.chain1,
        "chain2": interaction.chain2,
    }


def _dict_to_interaction(data: Dict[str, Any]) -> DetectedInteraction:
    """Convert a dictionary back to a DetectedInteraction."""
    return DetectedInteraction(
        res1_name=data["res1_name"],
        res1_num=data["res1_num"],
        res2_name=data["res2_name"],
        res2_num=data["res2_num"],
        interaction_type=InteractionType.from_string(data["interaction_type"]),
        res1_part=data["res1_part"],
        res2_part=data["res2_part"],
        distance=data["distance"],
        occupancy=data.get("occupancy", 1.0),
        chain1=data.get("chain1", ""),
        chain2=data.get("chain2", ""),
    )


def save_json(result: "ContactResult", filepath: Union[str, Path]) -> None:
    """
    Save ContactResult to JSON format.
    
    Human-readable format, good for interoperability with other tools.
    Note: Large trajectory score matrices may result in large files.
    
    Args:
        result: ContactResult to save.
        filepath: Path to output JSON file.
    """
    filepath = Path(filepath)
    
    # Prepare data dictionary
    data = {
        "version": SERIALIZATION_VERSION,
        "format": "kinship_contacts_json",
        "created_at": datetime.now().isoformat(),
        "scoring_type": result.scoring_type,
        "source_file": result.source_file,
        "metadata": result.metadata,
        "n_interactions": result.n_interactions,
        "n_frames": result.n_frames,
        "interactions": [_interaction_to_dict(i) for i in result.interactions],
    }
    
    # Handle scores DataFrame
    if result.scores is not None:
        data["scores"] = {
            "columns": result.scores.columns.tolist(),
            "data": result.scores.values.tolist(),
        }
    else:
        data["scores"] = None
    
    # Write to file
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def load_json(filepath: Union[str, Path]) -> "ContactResult":
    """
    Load ContactResult from JSON format.
    
    Args:
        filepath: Path to JSON file.
        
    Returns:
        Reconstructed ContactResult object.
    """
    # Import here to avoid circular imports
    from kinship.contacts.contact_analyzer import ContactResult
    
    filepath = Path(filepath)
    
    with open(filepath, "r") as f:
        data = json.load(f)
    
    # Version check
    if data.get("version") != SERIALIZATION_VERSION:
        warnings.warn(
            f"File version {data.get('version')} differs from current version "
            f"{SERIALIZATION_VERSION}. Some features may not work correctly."
        )
    
    # Reconstruct interactions
    interactions = [_dict_to_interaction(d) for d in data["interactions"]]
    
    # Reconstruct scores DataFrame
    scores = None
    if data["scores"] is not None:
        scores = pd.DataFrame(
            data["scores"]["data"],
            columns=data["scores"]["columns"],
        )
    
    return ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type=data["scoring_type"],
        source_file=data["source_file"],
        metadata=data["metadata"],
    )


def save_pickle(result: "ContactResult", filepath: Union[str, Path]) -> None:
    """
    Save ContactResult to pickle format.
    
    Fast and preserves all Python data types exactly.
    Best for temporary storage or when staying within Python ecosystem.
    
    Args:
        result: ContactResult to save.
        filepath: Path to output pickle file.
    """
    filepath = Path(filepath)
    
    data = {
        "version": SERIALIZATION_VERSION,
        "format": "kinship_contacts_pickle",
        "created_at": datetime.now().isoformat(),
        "result": result,
    }
    
    with open(filepath, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(filepath: Union[str, Path]) -> "ContactResult":
    """
    Load ContactResult from pickle format.
    
    Args:
        filepath: Path to pickle file.
        
    Returns:
        Reconstructed ContactResult object.
    """
    filepath = Path(filepath)
    
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    
    # Version check
    if data.get("version") != SERIALIZATION_VERSION:
        warnings.warn(
            f"File version {data.get('version')} differs from current version "
            f"{SERIALIZATION_VERSION}. Some features may not work correctly."
        )
    
    return data["result"]


def save_hdf5(result: "ContactResult", filepath: Union[str, Path]) -> None:
    """
    Save ContactResult to HDF5 format.
    
    Efficient binary format, ideal for large trajectory analyses on HPC.
    Supports compression and partial reads.
    
    Requires h5py package.
    
    Args:
        result: ContactResult to save.
        filepath: Path to output HDF5 file.
    """
    try:
        import h5py
    except ImportError:
        raise ImportError(
            "h5py is required for HDF5 format. Install with: pip install h5py"
        )
    
    filepath = Path(filepath)
    
    with h5py.File(filepath, "w") as f:
        # Metadata
        f.attrs["version"] = SERIALIZATION_VERSION
        f.attrs["format"] = "kinship_contacts_hdf5"
        f.attrs["created_at"] = datetime.now().isoformat()
        f.attrs["scoring_type"] = result.scoring_type
        f.attrs["source_file"] = result.source_file
        f.attrs["n_interactions"] = result.n_interactions
        f.attrs["n_frames"] = result.n_frames
        
        # Store metadata dict as JSON string
        f.attrs["metadata_json"] = json.dumps(result.metadata)
        
        # Interactions group
        interactions_grp = f.create_group("interactions")
        n_int = len(result.interactions)
        
        if n_int > 0:
            # Store as arrays for efficiency
            interactions_grp.create_dataset(
                "res1_name",
                data=np.array([i.res1_name for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "res1_num",
                data=np.array([i.res1_num for i in result.interactions]),
            )
            interactions_grp.create_dataset(
                "res2_name",
                data=np.array([i.res2_name for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "res2_num",
                data=np.array([i.res2_num for i in result.interactions]),
            )
            interactions_grp.create_dataset(
                "interaction_type",
                data=np.array(
                    [i.interaction_type.to_string() for i in result.interactions],
                    dtype="S20",
                ),
            )
            interactions_grp.create_dataset(
                "res1_part",
                data=np.array([i.res1_part for i in result.interactions], dtype="S5"),
            )
            interactions_grp.create_dataset(
                "res2_part",
                data=np.array([i.res2_part for i in result.interactions], dtype="S5"),
            )
            interactions_grp.create_dataset(
                "distance",
                data=np.array([i.distance for i in result.interactions]),
            )
            interactions_grp.create_dataset(
                "occupancy",
                data=np.array([i.occupancy for i in result.interactions]),
            )
            interactions_grp.create_dataset(
                "chain1",
                data=np.array([i.chain1 for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "chain2",
                data=np.array([i.chain2 for i in result.interactions], dtype="S10"),
            )
        
        # Scores matrix (if present)
        if result.scores is not None:
            scores_grp = f.create_group("scores")
            # Store column names
            scores_grp.create_dataset(
                "columns",
                data=np.array(result.scores.columns.tolist(), dtype="S100"),
            )
            # Store data with compression
            scores_grp.create_dataset(
                "data",
                data=result.scores.values,
                compression="gzip",
                compression_opts=4,
            )


def load_hdf5(filepath: Union[str, Path]) -> "ContactResult":
    """
    Load ContactResult from HDF5 format.
    
    Args:
        filepath: Path to HDF5 file.
        
    Returns:
        Reconstructed ContactResult object.
    """
    # Import here to avoid circular imports
    from kinship.contacts.contact_analyzer import ContactResult
    
    try:
        import h5py
    except ImportError:
        raise ImportError(
            "h5py is required for HDF5 format. Install with: pip install h5py"
        )
    
    filepath = Path(filepath)
    
    with h5py.File(filepath, "r") as f:
        # Version check
        version = f.attrs.get("version", "unknown")
        if version != SERIALIZATION_VERSION:
            warnings.warn(
                f"File version {version} differs from current version "
                f"{SERIALIZATION_VERSION}. Some features may not work correctly."
            )
        
        # Read metadata
        scoring_type = f.attrs["scoring_type"]
        source_file = f.attrs["source_file"]
        metadata = json.loads(f.attrs.get("metadata_json", "{}"))
        n_interactions = f.attrs["n_interactions"]
        
        # Read interactions
        interactions = []
        if n_interactions > 0:
            int_grp = f["interactions"]
            for i in range(n_interactions):
                interactions.append(DetectedInteraction(
                    res1_name=int_grp["res1_name"][i].decode("utf-8"),
                    res1_num=int(int_grp["res1_num"][i]),
                    res2_name=int_grp["res2_name"][i].decode("utf-8"),
                    res2_num=int(int_grp["res2_num"][i]),
                    interaction_type=InteractionType.from_string(
                        int_grp["interaction_type"][i].decode("utf-8")
                    ),
                    res1_part=int_grp["res1_part"][i].decode("utf-8"),
                    res2_part=int_grp["res2_part"][i].decode("utf-8"),
                    distance=float(int_grp["distance"][i]),
                    occupancy=float(int_grp["occupancy"][i]),
                    chain1=int_grp["chain1"][i].decode("utf-8") if "chain1" in int_grp else "",
                    chain2=int_grp["chain2"][i].decode("utf-8") if "chain2" in int_grp else "",
                ))
        
        # Read scores
        scores = None
        if "scores" in f:
            scores_grp = f["scores"]
            columns = [c.decode("utf-8") for c in scores_grp["columns"][:]]
            data = scores_grp["data"][:]
            scores = pd.DataFrame(data, columns=columns)
        
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type=scoring_type,
            source_file=source_file,
            metadata=metadata,
        )


# Format registry for auto-detection
FORMAT_EXTENSIONS = {
    ".json": ("json", save_json, load_json),
    ".pkl": ("pickle", save_pickle, load_pickle),
    ".pickle": ("pickle", save_pickle, load_pickle),
    ".h5": ("hdf5", save_hdf5, load_hdf5),
    ".hdf5": ("hdf5", save_hdf5, load_hdf5),
}


def save(
    result: "ContactResult",
    filepath: Union[str, Path],
    format: Optional[str] = None,
) -> None:
    """
    Save ContactResult to file with auto-detected format.
    
    Args:
        result: ContactResult to save.
        filepath: Path to output file.
        format: Format to use ('json', 'pickle', 'hdf5'). 
                If None, auto-detect from extension.
    
    Example:
        >>> result = analyzer.analyze_trajectory("protein.pdb", "traj.dcd")
        >>> save(result, "contacts.h5")  # HDF5 format
        >>> save(result, "contacts.json")  # JSON format
    """
    filepath = Path(filepath)
    
    if format is None:
        ext = filepath.suffix.lower()
        if ext not in FORMAT_EXTENSIONS:
            raise ValueError(
                f"Unknown file extension: {ext}. "
                f"Supported: {list(FORMAT_EXTENSIONS.keys())}"
            )
        format_name, save_fn, _ = FORMAT_EXTENSIONS[ext]
    else:
        format = format.lower()
        save_fns = {
            "json": save_json,
            "pickle": save_pickle,
            "hdf5": save_hdf5,
        }
        if format not in save_fns:
            raise ValueError(f"Unknown format: {format}. Supported: {list(save_fns.keys())}")
        save_fn = save_fns[format]
    
    save_fn(result, filepath)


def load(filepath: Union[str, Path], format: Optional[str] = None) -> "ContactResult":
    """
    Load ContactResult from file with auto-detected format.
    
    Args:
        filepath: Path to input file.
        format: Format to use ('json', 'pickle', 'hdf5'). 
                If None, auto-detect from extension.
    
    Returns:
        Loaded ContactResult object.
    
    Example:
        >>> result = load("contacts.h5")
        >>> print(result.n_interactions)
    """
    filepath = Path(filepath)
    
    if format is None:
        ext = filepath.suffix.lower()
        if ext not in FORMAT_EXTENSIONS:
            raise ValueError(
                f"Unknown file extension: {ext}. "
                f"Supported: {list(FORMAT_EXTENSIONS.keys())}"
            )
        format_name, _, load_fn = FORMAT_EXTENSIONS[ext]
    else:
        format = format.lower()
        load_fns = {
            "json": load_json,
            "pickle": load_pickle,
            "hdf5": load_hdf5,
        }
        if format not in load_fns:
            raise ValueError(f"Unknown format: {format}. Supported: {list(load_fns.keys())}")
        load_fn = load_fns[format]
    
    return load_fn(filepath)
