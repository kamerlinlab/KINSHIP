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
from typing import Dict, Any, Optional, Union
from datetime import datetime
import warnings

import numpy as np
import pandas as pd

from kinship.contacts.interaction_types import InteractionType
from kinship.contacts.detectors.base import Interaction
from kinship.contacts.contact_result import ContactResult
from kinship.core.endpoints import Endpoint


# Version for format compatibility checking
SERIALIZATION_VERSION = "2.0.0"


def _json_default(obj: Any) -> Any:
    """Encode NumPy scalars/arrays so HDF5/JSON dumps do not fail on int64."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default)


def _interaction_to_dict(interaction: Interaction) -> Dict[str, Any]:
    """Convert a Interaction to a dictionary."""
    return {
        "endpoint1": interaction.endpoint1.to_dict(),
        "endpoint2": interaction.endpoint2.to_dict(),
        "res1_name": interaction.endpoint1.name,
        "res1_num": interaction.endpoint1.number,
        "res2_name": interaction.endpoint2.name,
        "res2_num": interaction.endpoint2.number,
        "interaction_type": interaction.interaction_type.to_string(),
        "res1_part": interaction.endpoint1.part,
        "res2_part": interaction.endpoint2.part,
        "distance": interaction.distance,
        "occupancy": interaction.occupancy,
        "chain1": interaction.endpoint1.chain,
        "chain2": interaction.endpoint2.chain,
        "metadata": interaction.metadata,
        "res1_water_info": interaction.endpoint1.water_info,
        "res2_water_info": interaction.endpoint2.water_info,
    }


def _dict_to_interaction(data: Dict[str, Any]) -> Interaction:
    """Convert a dictionary back to a Interaction."""
    if "endpoint1" in data and "endpoint2" in data:
        return Interaction(
            Endpoint.from_dict(data["endpoint1"]),
            Endpoint.from_dict(data["endpoint2"]),
            InteractionType.from_string(data["interaction_type"]),
            distance=data["distance"],
            occupancy=data.get("occupancy", 1.0),
            metadata=data.get("metadata", {}),
        )
    return Interaction(
        Endpoint.from_residue(
            data["res1_name"],
            data["res1_num"],
            chain=data.get("chain1", ""),
            part=data.get("res1_part", "sc"),
            water_info=data.get("res1_water_info") or None,
        ),
        Endpoint.from_residue(
            data["res2_name"],
            data["res2_num"],
            chain=data.get("chain2", ""),
            part=data.get("res2_part", "sc"),
            water_info=data.get("res2_water_info") or None,
        ),
        InteractionType.from_string(data["interaction_type"]),
        distance=data["distance"],
        occupancy=data.get("occupancy", 1.0),
        metadata=data.get("metadata", {}),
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
        "score_channels": {
            name: {
                "columns": frame.columns.tolist(),
                "index": frame.index.tolist(),
                "data": frame.values.tolist(),
            }
            for name, frame in result.score_channels.items()
        },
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
        json.dump(data, f, indent=2, default=_json_default)


def load_json(filepath: Union[str, Path]) -> "ContactResult":
    """
    Load ContactResult from JSON format.
    
    Args:
        filepath: Path to JSON file.
        
    Returns:
        Reconstructed ContactResult object.
    """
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
    score_channels = {
        name: pd.DataFrame(
            channel["data"],
            columns=channel["columns"],
            index=channel.get("index"),
        )
        for name, channel in data.get("score_channels", {}).items()
    }
    
    return ContactResult(
        interactions=interactions,
        scores=scores,
        scoring_type=data["scoring_type"],
        source_file=data["source_file"],
        metadata=data["metadata"],
        score_channels=score_channels,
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
        f.attrs["metadata_json"] = _dumps(result.metadata)
        
        # Interactions group
        interactions_grp = f.create_group("interactions")
        string_type = h5py.string_dtype(encoding="utf-8")
        n_int = len(result.interactions)
        
        if n_int > 0:
            # Store as arrays for efficiency
            interactions_grp.create_dataset(
                "res1_name",
                data=np.array([i.endpoint1.name for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "res1_num",
                data=np.array([i.endpoint1.number for i in result.interactions]),
            )
            interactions_grp.create_dataset(
                "res2_name",
                data=np.array([i.endpoint2.name for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "res2_num",
                data=np.array([i.endpoint2.number for i in result.interactions]),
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
                data=np.array([i.endpoint1.part for i in result.interactions], dtype="S5"),
            )
            interactions_grp.create_dataset(
                "res2_part",
                data=np.array([i.endpoint2.part for i in result.interactions], dtype="S5"),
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
                data=np.array([i.endpoint1.chain for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "chain2",
                data=np.array([i.endpoint2.chain for i in result.interactions], dtype="S10"),
            )
            interactions_grp.create_dataset(
                "metadata_json",
                data=np.array([_dumps(i.metadata) for i in result.interactions], dtype=string_type),
            )
            interactions_grp.create_dataset(
                "res1_water_info_json",
                data=np.array([_dumps(i.endpoint1.water_info or {}) for i in result.interactions], dtype=string_type),
            )
            interactions_grp.create_dataset(
                "res2_water_info_json",
                data=np.array([_dumps(i.endpoint2.water_info or {}) for i in result.interactions], dtype=string_type),
            )
            interactions_grp.create_dataset(
                "endpoints_json",
                data=np.array(
                    [
                        _dumps({"endpoint1": i.endpoint1.to_dict(), "endpoint2": i.endpoint2.to_dict()})
                        for i in result.interactions
                    ],
                    dtype=string_type,
                ),
            )
        
        # Scores matrix (if present)
        if result.scores is not None:
            scores_grp = f.create_group("scores")
            # Store column names
            scores_grp.create_dataset(
                "columns",
                data=np.array(result.scores.columns.tolist(), dtype=string_type),
            )
            # Store data with compression
            scores_grp.create_dataset(
                "data",
                data=result.scores.values,
                compression="gzip",
                compression_opts=4,
            )
        if result.score_channels:
            channels_grp = f.create_group("score_channels")
            string_type = h5py.string_dtype(encoding="utf-8")
            for name, frame in result.score_channels.items():
                channel_grp = channels_grp.create_group(name)
                channel_grp.create_dataset(
                    "columns",
                    data=np.array(frame.columns.tolist(), dtype=string_type),
                )
                channel_grp.create_dataset(
                    "data",
                    data=frame.values,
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
                endpoints = (
                    json.loads(int_grp["endpoints_json"][i])
                    if "endpoints_json" in int_grp
                    else None
                )
                res1_part = int_grp["res1_part"][i].decode("utf-8")
                res2_part = int_grp["res2_part"][i].decode("utf-8")
                chain1 = int_grp["chain1"][i].decode("utf-8") if "chain1" in int_grp else ""
                chain2 = int_grp["chain2"][i].decode("utf-8") if "chain2" in int_grp else ""
                water1 = json.loads(int_grp["res1_water_info_json"][i]) if "res1_water_info_json" in int_grp else {}
                water2 = json.loads(int_grp["res2_water_info_json"][i]) if "res2_water_info_json" in int_grp else {}
                if endpoints:
                    endpoint1 = Endpoint.from_dict(endpoints["endpoint1"])
                    endpoint2 = Endpoint.from_dict(endpoints["endpoint2"])
                else:
                    endpoint1 = Endpoint.from_residue(
                        int_grp["res1_name"][i].decode("utf-8"),
                        int(int_grp["res1_num"][i]),
                        chain=chain1,
                        part=res1_part,
                        water_info=water1 or None,
                    )
                    endpoint2 = Endpoint.from_residue(
                        int_grp["res2_name"][i].decode("utf-8"),
                        int(int_grp["res2_num"][i]),
                        chain=chain2,
                        part=res2_part,
                        water_info=water2 or None,
                    )
                interactions.append(Interaction(
                    endpoint1,
                    endpoint2,
                    InteractionType.from_string(
                        int_grp["interaction_type"][i].decode("utf-8")
                    ),
                    distance=float(int_grp["distance"][i]),
                    occupancy=float(int_grp["occupancy"][i]),
                    metadata=json.loads(int_grp["metadata_json"][i]) if "metadata_json" in int_grp else {},
                ))
        
        # Read scores
        scores = None
        if "scores" in f:
            scores_grp = f["scores"]
            columns = [c.decode("utf-8") for c in scores_grp["columns"][:]]
            data = scores_grp["data"][:]
            scores = pd.DataFrame(data, columns=columns)
        score_channels = {}
        if "score_channels" in f:
            for name, channel_grp in f["score_channels"].items():
                columns = [
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in channel_grp["columns"][:]
                ]
                score_channels[name] = pd.DataFrame(
                    channel_grp["data"][:],
                    columns=columns,
                )
        
        return ContactResult(
            interactions=interactions,
            scores=scores,
            scoring_type=scoring_type,
            source_file=source_file,
            metadata=metadata,
            score_channels=score_channels,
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
