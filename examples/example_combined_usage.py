"""
Example usage of KINSHIP using both KIN and KIF capabilities.

This example demonstrates how to:
1. Use both KIN and KIF analysis on the same dataset
2. Compare conserved interactions with dynamically important ones
3. Identify residues that are both conserved and functionally important
"""

import numpy as np
from kinship import KINSHIPNetwork, Interaction

def main():
    print("=" * 60)
    print("KINSHIP Example: Combined KIN + KIF Analysis")
    print("=" * 60)
    print()
    
    # Create a KINSHIPNetwork with both capabilities
    print("1. Creating KINSHIPNetwork with both KIN and KIF...")
    network = KINSHIPNetwork(
        name="Enzyme_Combined",
        use_kin=True,
        use_kif=True
    )
    print(f"   Created: {network}")
    print()
    
    # Part 1: KIN Analysis - Add structures from protein family
    print("2. Part 1: KIN Analysis - Adding structures from protein family...")
    
    # Add 3 structures with varying interaction patterns
    for struct_id in range(1, 4):
        interactions = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
        ]
        
        # Add structure-specific interactions
        if struct_id != 2:  # Present in structures 1 and 3
            interactions.append(
                Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.2)
            )
        
        network.add_structure(f"STRUCT_{struct_id}", interactions)
        print(f"   Added STRUCT_{struct_id} with {len(interactions)} interactions")
    
    print()
    
    # Find conserved interactions
    print("3. Finding conserved interactions (≥66% conservation)...")
    conserved = network.find_conserved_interactions(min_conservation=0.66)
    print(f"   Found {len(conserved)} conserved interactions:")
    for interaction in conserved:
        print(f"   - {interaction.residue1} <-> {interaction.residue2}")
    print()
    
    # Part 2: KIF Analysis - Add MD trajectory data for one structure
    print("4. Part 2: KIF Analysis - Adding MD trajectory data...")
    
    network.set_target_type("continuous")
    print("   Target type: continuous (e.g., RMSD or distance)")
    print()
    
    # Simulate 50 frames with varying target values
    np.random.seed(42)
    n_frames = 50
    
    print(f"   Adding {n_frames} trajectory frames...")
    for frame_idx in range(n_frames):
        # Target value varies (e.g., reaction coordinate)
        target_value = 5.0 + 3.0 * np.sin(frame_idx * 0.3) + np.random.normal(0, 0.5)
        
        frame_interactions = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8 + np.random.normal(0, 0.1)),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9 + np.random.normal(0, 0.1)),
        ]
        
        # Add interaction that correlates with target
        if target_value > 5.5:  # Present at high target values
            if np.random.random() > 0.3:
                frame_interactions.append(
                    Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.2 + np.random.normal(0, 0.2))
                )
        
        network.add_frame_interactions(frame_interactions, target_value)
    
    print(f"   Added {n_frames} frames")
    print()
    
    # Calculate importance scores
    print("5. Calculating interaction importance scores...")
    importance_scores = network.calculate_importance_scores(method="correlation")
    print(f"   Calculated importance for {len(importance_scores)} interactions")
    print()
    
    # Compare conserved vs important interactions
    print("6. Comparing conserved (KIN) vs important (KIF) interactions...")
    
    # Get conserved interaction identifiers
    conserved_ids = set([
        f"{i.residue1}-{i.residue2}-{i.interaction_type}"
        for i in conserved
    ])
    
    # Get important interaction identifiers
    top_important = network.get_top_interactions(n=5)
    important_ids = set([int_id for int_id, _ in top_important])
    
    # Find overlap
    overlap = conserved_ids & important_ids
    
    print(f"   Conserved interactions (KIN): {len(conserved_ids)}")
    print(f"   Important interactions (KIF): {len(important_ids)}")
    print(f"   Overlap (both conserved AND important): {len(overlap)}")
    
    if overlap:
        print("   Interactions that are both conserved and functionally important:")
        for int_id in overlap:
            print(f"   - {int_id}")
    print()
    
    # Perform combined analysis
    print("7. Performing combined analysis...")
    results = network.analyze()
    
    print("   KIN Results:")
    print(f"   - Structures analyzed: {results['kin_analysis']['num_structures']}")
    print(f"   - Conserved interactions: {results['kin_analysis']['num_conserved']}")
    
    print("   KIF Results:")
    print(f"   - Frames analyzed: {results['kif_analysis']['num_frames']}")
    print(f"   - Unique interactions: {results['kif_analysis']['num_unique_interactions']}")
    print()
    
    # Generate visualizations for both
    print("8. Generating visualization scripts...")
    network.visualize("output_combined_visualization.py", analysis_type="both", format="pymol")
    print("   Saved:")
    print("   - output_combined_visualization_kin.py (conserved network)")
    print("   - output_combined_visualization_kif.py (important interactions)")
    print()
    
    print("=" * 60)
    print("Combined Analysis Complete!")
    print("=" * 60)
    print()
    print("Key Insights:")
    print("- KIN identified evolutionarily conserved interactions across the family")
    print("- KIF identified functionally important interactions for conformational change")
    print("- Interactions appearing in both analyses are:")
    print("  * Evolutionarily conserved")
    print("  * Functionally important")
    print("  * Excellent targets for mutagenesis studies!")
    print()


if __name__ == "__main__":
    main()
