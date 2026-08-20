
from kinship.contacts.contact_analyzer import ContactAnalyzer
from kinship.watcon.watcon_network import WatConNetwork
import logging 

logging.basicConfig(
    level=logging.DEBUG,  # Show DEBUG, INFO, WARNING, ERROR, CRITICAL
    format='%(levelname)-8s | %(name)s | %(message)s'
)

pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt_reallyfixed.pqr'
traj_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt.trr'

#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/waters.pdb'
#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/peptide_water_ion.pdb'

# Initialize WatConNetwork with contact analyzer configuration
contact_config = {
    'scoring': 'binary',
    'min_sequence_separation': 5,
    'max_ca_distance': 4.0
}

#network = WatConNetwork("watcon_test", contact_analyzer_config=contact_config)
#
## Add structure with water clustering (auto-detects density-based for trajectories)
#network.add_structure(
#    'test',
#    topology=pdb_file,
#    trajectory=traj_file,
#    water_mode='individual',
#    water_clustering_method='density'
#)
#
## Convert results to DataFrame for analysis
#df = network.to_dataframe()
#print(f"Loaded {len(df)} interactions")
#
## Visualize conserved interactions in PyMOL
#network.visualize(
#    '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/test.pml',
#    format='pymol',
#    min_conservation=0.0,
#    color_by_type=True,
#    weighted=True
#)
#print("PyMOL script generated: test.pml")
#
#print(df)

# Test KINNetwork (discrete contact network)
print("\n" + "="*60)
print("Testing KINNetwork (discrete scoring)")
print("="*60)

from kinship.kin.kin_network import KINNetwork
from kinship.contacts.contact_analyzer import ContactAnalyzer

# Analyze a single frame to get discrete contact results
analyzer = ContactAnalyzer(scoring='binary')
single_frame_result = analyzer.analyze(pdb_file)
print(f"Single-frame analysis: {len(single_frame_result.interactions)} interactions detected")

# Convert to KINNetwork
kin_network = single_frame_result.to_network(name="test_kin")
print(f"KINNetwork created with {len(kin_network)} interactions")
print(f"Network residues: {len(kin_network.get_residues())}")

# Test DataFrame export
kin_df = kin_network.to_dataframe()
print(kin_df)
print(f"KINNetwork DataFrame shape: {kin_df.shape}")
print("KINNetwork test: ✓ PASSED\n")


# Test KIFNetwork (continuous scoring with trajectory analysis)
print("="*60)
print("Testing KIFNetwork (continuous scoring)")
print("="*60)

from kinship.kif.kif_network import KIFNetwork
import numpy as np

# Analyze trajectory with continuous scoring
analyzer_kif = ContactAnalyzer(scoring='sigmoid')
trajectory_result = analyzer_kif.analyze(pdb_file, traj_file, fast=True)
print(f"Trajectory analysis: {len(trajectory_result.interactions)} interactions, {len(trajectory_result.scores)} frames")

# Create target values (simulate with random RMSD-like values for testing)
n_frames = len(trajectory_result.scores)
target_values = np.linspace(0.5, 2.5, n_frames)  # Simulate RMSD values

# Convert to KIFNetwork
kif_network = trajectory_result.to_kif_network(target_values=target_values, name="test_kif")
print(f"KIFNetwork created with {len(kif_network)} interactions")
print(f"KIFNetwork target values: min={kif_network.target_values.min():.2f}, max={kif_network.target_values.max():.2f}")

# Test DataFrame export
kif_df = kif_network.to_dataframe()
print(kif_df)
print(f"KIFNetwork DataFrame shape: {kif_df.shape}")
print("KIFNetwork test: ✓ PASSED\n")

# Summary statistics
