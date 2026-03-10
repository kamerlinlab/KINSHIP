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
traj_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt_trunc.dcd'

#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/waters.pdb'
#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/peptide_water_ion.pdb'
network = WatConNetwork(name='test_waters')
#analyzer = WatConAnalyzer(network=network)
analyzer = ContactAnalyzer(scoring='binary', min_sequence_separation=5, max_ca_distance=8.0)

'''
result_network = analyzer._analyze_trajectory(
    pdb_file,
    traj_file,
    protein_selection="protein",
    contact_cutoff=3.0,
    stride=1,
    water_site_clustering=False,
    water_site_cutoff=1.0
    )
'''
result = analyzer.analyze(pdb_file, traj_file, ca_only=False, include_waters=True, fast=True, solvate_protein=True, solvate_radius=8.0, water_names={'WAT', 'HOH', 'H2O', 'SOL', 'TIP3', 'TIP4', 'TIP5'})
#df = result.to_dataframe()
df = result.to_dataframe()
result_filtered = result.filter_by_type([InteractionType.HBOND])
df = result_filtered.to_dataframe()
print(df)
#print(df[df['occupancy']!=1.0])
df.to_csv('/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/test_fast.csv')
# Summary statistics
"""
analysis = result_network.analyze()
print("\nNetwork Statistics:")
for key, value in analysis.items():
    print(f"  {key}: {value}")

# All interactions
print(f"\nTotal Interactions: {len(result_network.interactions)}")

# Break down by type
print("\nInteractions by Type:")
water_water = result_network.get_water_water_interactions()
water_protein = result_network.get_water_protein_interactions()
water_bridges = result_network.get_water_bridges()

print(f"  Water-Water: {len(water_water)}")
print(f"  Water-Protein: {len(water_protein)}")
print(f"  Water Bridges: {len(water_bridges)}")

# Print details of each interaction
print("\n" + "-" * 70)
print("DETAILED INTERACTIONS")
print("-" * 70)

for i, interaction in enumerate(result_network.interactions, 1):
    print(f"\n[{i}] {interaction.residue1} ↔ {interaction.residue2}")
    print(f"    Type: {interaction.interaction_type}")
    print(f"    Distance: {interaction.distance:.2f} Å")
    print(f"    Frequency: {interaction.frequency:.2f}")
    if interaction.metadata:
        print(f"    Metadata:")
        for key, val in interaction.metadata.items():
            print(f"      - {key}: {val}")
"""