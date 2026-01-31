"""
Example usage of KINSHIP for KIN analysis (conserved networks).

This example demonstrates how to:
1. Create a KINSHIPNetwork configured for KIN analysis
2. Add interactions from multiple structures
3. Find conserved interactions across structures
4. Identify missing interactions in a target structure
5. Generate visualization scripts
"""

import numpy as np
from kinship import KINSHIPNetwork, Interaction

def main():
    print("=" * 60)
    print("KINSHIP Example: KIN Analysis (Conserved Networks)")
    print("=" * 60)
    print()
    
    # Create a KINSHIPNetwork configured for KIN analysis only
    print("1. Creating KINSHIPNetwork for KIN analysis...")
    network = KINSHIPNetwork(
        name="BetaLactamase_KIN",
        use_kin=True,
        use_kif=False
    )
    print(f"   Created: {network}")
    print()
    
    # Simulate adding interactions from multiple structures
    print("2. Adding interactions from multiple structures...")
    
    # Structure 1 interactions
    structure1_interactions = [
        Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
        Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
        Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.2),
        Interaction("LYS-40-A", "GLU-45-A", "salt_bridge", 3.5),
    ]
    network.add_structure("1ABC", structure1_interactions)
    print(f"   Added structure 1ABC with {len(structure1_interactions)} interactions")
    
    # Structure 2 interactions (similar but missing one)
    structure2_interactions = [
        Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.7),
        Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 3.0),
        Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.1),
        # Missing the LYS-GLU salt bridge
    ]
    network.add_structure("2DEF", structure2_interactions)
    print(f"   Added structure 2DEF with {len(structure2_interactions)} interactions")
    
    # Structure 3 interactions
    structure3_interactions = [
        Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.9),
        Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.8),
        Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.3),
        Interaction("LYS-40-A", "GLU-45-A", "salt_bridge", 3.6),
        Interaction("VAL-50-A", "ILE-55-A", "hydrophobic", 4.5),  # Unique to this structure
    ]
    network.add_structure("3GHI", structure3_interactions)
    print(f"   Added structure 3GHI with {len(structure3_interactions)} interactions")
    print()
    
    # Find conserved interactions
    print("3. Finding conserved interactions (present in ≥66% of structures)...")
    conserved = network.find_conserved_interactions(min_conservation=0.66)
    print(f"   Found {len(conserved)} conserved interactions:")
    for interaction in conserved:
        print(f"   - {interaction.residue1} <-> {interaction.residue2} "
              f"({interaction.interaction_type}): "
              f"conservation={interaction.frequency:.2%}")
    print()
    
    # Find missing interactions in structure 2
    print("4. Finding missing conserved interactions in structure 2DEF...")
    missing = network.find_missing_interactions("2DEF", min_conservation=0.66)
    print(f"   Found {len(missing)} missing interactions:")
    for interaction in missing:
        print(f"   - {interaction.residue1} <-> {interaction.residue2} "
              f"({interaction.interaction_type})")
    print()
    
    # Calculate similarity matrix
    print("5. Calculating structure similarity matrix...")
    similarity_matrix = network.get_similarity_matrix()
    print("   Similarity matrix:")
    print(similarity_matrix.round(3))
    print()
    
    # Perform full analysis
    print("6. Performing complete KIN analysis...")
    results = network.analyze()
    print(f"   Analysis complete:")
    print(f"   - Number of structures: {results['kin_analysis']['num_structures']}")
    print(f"   - Total interactions: {results['kin_analysis']['total_interactions']}")
    print(f"   - Conserved interactions: {results['kin_analysis']['num_conserved']}")
    print()
    
    # Generate visualization
    print("7. Generating PyMOL visualization script...")
    network.visualize("output_kin_visualization.py", analysis_type="kin", format="pymol")
    print("   Saved to: output_kin_visualization.py")
    print()
    
    print("=" * 60)
    print("KIN Analysis Complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("- Load a PDB structure in PyMOL")
    print("- Run the generated script: @output_kin_visualization.py")
    print("- The conserved interactions will be displayed on the structure")
    print()


if __name__ == "__main__":
    main()
