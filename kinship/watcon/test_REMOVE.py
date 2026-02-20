from kinship.watcon.watcon_analyzer import WatConAnalyzer
from kinship.watcon.watcon_network import WatConNetwork
from MDAnalysis import Universe
from pathlib import Path
import logging 

logging.basicConfig(
    level=logging.DEBUG,  # Show DEBUG, INFO, WARNING, ERROR, CRITICAL
    format='%(levelname)-8s | %(name)s | %(message)s'
)

pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt.gro'
traj_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/npt.trr'

#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/waters.pdb'
#pdb_file = '/Users/abrownless3/Documents/Spring2026/KINSHIP/test_files/peptide_water_ion.pdb'
network = WatConNetwork(name='test_waters')
analyzer = WatConAnalyzer(network=network)

result_network = analyzer.analyze_trajectory(
    pdb_file,
    traj_file,
    protein_selection="protein",
    contact_cutoff=3.0,
    stride=1,
    water_site_clustering=False,
    water_site_cutoff=1.0
    )

# Summary statistics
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