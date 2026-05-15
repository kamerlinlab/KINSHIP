#from kinship.watcon.watcon_analyzer import WatConAnalyzer
from kinship.contacts.contact_analyzer import ContactAnalyzer, InteractionType
from kinship.watcon.watcon_network import WatConNetwork
from MDAnalysis import Universe
from pathlib import Path
import logging 

logging.basicConfig(
    level=logging.DEBUG,  # Show DEBUG, INFO, WARNING, ERROR, CRITICAL
    format='%(levelname)-8s | %(name)s | %(message)s'
)

pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt_reallyfixed.pqr'
traj_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt.trr'

#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/waters.pdb'
#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/peptide_water_ion.pdb'

#analyzer = WatConAnalyzer(network=network)
#analyzer = ContactAnalyzer(scoring='binary', min_sequence_separation=5, max_ca_distance=8.0)

network = WatConNetwork("watcon_test", {'scoring': 'binary', 'min_sequence_separation': 5, 'max_ca_distance': 4.0})
network.add_structure('test', topology=pdb_file, trajectory=traj_file, water_mode='clustered', water_clustering_method='density')
df = network.to_dataframe()
network.visualize('/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/test.pml', kwargs={'min_frequency': 0.0, 'min_conservation': 0.0})
#print(df)

#result = analyzer.analyze(pdb_file, traj_file, ca_only=False, include_waters=True, water_mode='individual', fast=True, solvate_protein=True, solvate_radius=8.0, water_names={'WAT', 'HOH', 'H2O', 'SOL', 'TIP3', 'TIP4', 'TIP5'})


#df = result.to_dataframe()
#df = result.to_dataframe()
#result_filtered = result.filter_by_type([InteractionType.HBOND])
#df = result_filtered.to_dataframe()
print(df)

#watcon = result.to_watcon_network()
#print(watcon.get_residues())

#df.to_csv('/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/test_fast.csv')
# Summary statistics
