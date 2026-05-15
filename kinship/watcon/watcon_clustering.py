"""WatCon-specific clustering module"""
from dataclasses import dataclass

import numpy as np
from typing import Dict, Any, Tuple
from MDAnalysis import Universe
import MDAnalysis as mda
from MDAnalysis.analysis.distances import distance_array
import logging



logger = logging.getLogger(__name__)

@dataclass
class WaterCluster:
    """Virtual residue to represent water cluster"""
    cluster_id: int
    structure_id: str 
    center: np.ndarray
    metadata: Dict[str, Any]

    def to_residue_name(self) -> str:
        return f"WCL{self.cluster_id}"


def compute_water_density_sites(universe: Universe,
                                     source_file: str, 
                                     water_names: set[str], 
                                     output_name: str = 'density_clusters',
                                     alt_path: str='.') -> np.ndarray:
    """
    Calculate density of water positions, output density file, calculate hotspots from densities, and output PDB file corresponding to cluster hotspots.
    Best for clustering of water positions in trajectories.

    Parameters
    ----------
    universe: MDAnalysis universe object
    water_name : str
        Resnames for water
    water_oxygen : str
        Atom name for water oxygens
    output_name : str
        Basename for output file (will automatically be given the .dx extension)
    
    Returns
    -------
    array-like
        Coordinates of density hotspots
    """
    from MDAnalysis.analysis import align, density
    from gridData import Grid
    import scipy.ndimage as ndimage
    import subprocess

    avg = align.AverageStructure(universe, universe, select='name CA').run()
    avg_universe = avg.results.universe
    align.AlignTraj(universe, avg_universe, select='name CA', filename='tmp.dcd', in_memory=False).run()

    u = mda.Universe(source_file, 'tmp.dcd')

    ag = u.select_atoms(f'protein') #Make more general later
    ag.write(f'{alt_path}/{output_name}_aligned.pdb') #Change this to a user-given path

    ow = u.select_atoms(f"(resname {' '.join([f for f in water_names])} and name O*) and (sphzone 12.0 protein)")

    logger.info(f'Using {len(ow)} water molecules for density analysis')
    D = density.DensityAnalysis(ow, delta=1.0)
    D.run()
    D.results.density.convert_density('TIP3P')

    logger.info(f'Exporting density grid to {output_name}.dx')
    D.density.export(f"{alt_path}/{output_name}.dx", type='double')

    grid = Grid(f"{alt_path}/{output_name}.dx")
    data = grid.grid
    origin = np.array(grid.origin)
    delta = np.array(grid.delta)

    neighborhood = np.ones((3,3,3))
    local_max = (data == ndimage.maximum_filter(data, footprint=neighborhood))
    hotspot_indices = np.argwhere(local_max & (data > 1.5))
    
    hotspot_coords = np.array([origin + idx * delta for idx in hotspot_indices])
    density_values = np.array([data[tuple(idx)] for idx in hotspot_indices])

    unique_labels = np.arange(len(hotspot_coords))
    cluster_centers_dict = {label: hotspot_coords[i] for i, label in enumerate(unique_labels)}

    with open(f"{alt_path}/{output_name}.pdb", 'w') as FILE: 
        for label, (x, y, z) in zip(unique_labels, hotspot_coords):
            FILE.write(
                f"ATOM  {label:5d}  O   WCL A{label+1000:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{0.00:6.2f}          O\n"
            )
    subprocess.run(["rm", "tmp.dcd"], check=True) #Remove temporary dcd    

    return hotspot_coords, density_values, cluster_centers_dict

def assign_waters_to_sites(water_positions, site_centroids, cutoff):
    """
    Assign water positions to cluster centers by distance

    Returns a dict mapping water_index -> list of site_indices within cutoff.
    Waters with no site within cutoff are excluded from the result.
    """
    if len(site_centroids) == 0:
        return np.array([], dtype=int), {}, {}  # No sites to assign to, return empty results
    
    # distance_array expects 2D inputs: (n, 3) and (m, 3)

    water_positions = np.atleast_2d(water_positions)
    
    cluster_centroids = np.atleast_2d(np.array(list(site_centroids.values())))
    cluster_centers_dict = site_centroids # Renaming only, remove later for clarity
    dists = distance_array(water_positions, cluster_centroids)  # shape (n_waters, n_sites)
    

    cluster_labels = np.full(len(water_positions), -1, dtype=int)  # Initialize all as unassigned (-1)
    site_ids = list(site_centroids.keys())

    
    for water_idx, water_dists in enumerate(dists):
        nearest_idx = np.argmin(water_dists)
        if water_dists[nearest_idx] < cutoff:
            cluster_labels[water_idx] = site_ids[nearest_idx]   

    metadata = get_cluster_metadata(water_positions, cluster_labels, site_centroids)
    return cluster_labels, cluster_centers_dict, metadata 
       
def cluster_water_coordinates(water_coords: np.ndarray, 
                              method: str='hdbscan', 
                              min_samples: int=10, 
                              eps: float=0.0,
                              n_jobs: int=1,
                              **kwargs) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, Dict[str, Any]]]:
    """Cluster water coordinates using specified method -- best for static structure or small number of trajectory frames"""
    from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS

    try:
        water_coords = np.array(water_coords).reshape(-1,3)
    except:
        raise ValueError("Couldn't reshape coordinates correctly, check your inputs.")

    if method == 'optics':
        logger.info('Using OPTICS clustering')
        clustering = OPTICS(min_samples=min_samples, eps=eps, n_jobs=n_jobs).fit(water_coords)
    elif method == 'dbscan':
        logger.info('Using DBSCAN clustering')
        clustering = DBSCAN(min_samples=min_samples, eps=eps, n_jobs=n_jobs).fit(water_coords)
    elif method == 'hdbscan':
        logger.info('Using HDBSCAN clustering')
        logger.info(f'Parameters: min_samples={min_samples}, eps={eps}, water_coords.shape={water_coords.shape}')
        clustering = HDBSCAN(min_cluster_size=min_samples, cluster_selection_epsilon=eps, algorithm='kd_tree', n_jobs=n_jobs).fit(water_coords)
    
    cluster_labels = clustering.labels_
    unique_labels = np.unique(cluster_labels)
    unique_labels.sort() 
    cluster_centers_dict = {}
    for label in unique_labels:
        if label != -1: #Skip -1 "noise" label
            cluster_indices = np.where((cluster_labels == label) & (cluster_labels!=-1))[0]
            cluster_center = np.mean(np.array([water_coords[i] for i in cluster_indices]), axis=0)
            cluster_centers_dict[label] = cluster_center

    metadata = get_cluster_metadata(water_coords, cluster_labels, cluster_centers_dict)
    return cluster_labels, cluster_centers_dict, metadata


def get_cluster_metadata(
        water_coords: np.ndarray,
        cluster_labels: np.ndarray,
        cluster_centers: Dict[int, np.ndarray],
        density_values: Dict[int, float] = None
) -> Dict[int, Dict[str, Any]]:
    metadata = {}
    for cluster_id, center in cluster_centers.items():
        mask = cluster_labels == cluster_id
        coords_in_cluster = water_coords[mask]

        if len(coords_in_cluster) == 0:
            continue # Skip empty clusters
        metadata[cluster_id] = {
            'size': np.sum(mask),
            'center': center,
            'std_dev': np.std(coords_in_cluster, axis=0),
            'radius': np.max(np.linalg.norm(coords_in_cluster-center, axis=1)),
            'occupancy': np.sum(mask) / len(water_coords),
            'density': np.sum(mask) / (4/3 * np.pi * (np.max(np.linalg.norm(coords_in_cluster-center, axis=1))**3)),
        }

        if density_values and cluster_id in density_values:
            metadata[cluster_id]['grid_density'] = density_values[cluster_id]
    return metadata 

