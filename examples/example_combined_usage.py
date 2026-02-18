"""
Example usage of KINSHIP combining KIN and KIF analyses.

This example demonstrates how to:
1. Use KINNetwork for conservation analysis across structures
2. Use KIFNetwork for importance analysis across trajectory frames
3. Compare conserved interactions with dynamically important ones
4. Identify residues that are both conserved and functionally important
"""

import numpy as np
from kinship import KINNetwork, KIFNetwork, Interaction

def main():
    print("=" * 60)
    print("KINSHIP Example: Combined KIN + KIF Analysis")
    print("=" * 60)
    print()
    
    # ========================================
    # Part 1: KIN Analysis - Conservation
    # ========================================
    print("Part 1: KIN Conservation Analysis")
    print("-" * 40)
    print()
    
    # Create a KINNetwork for conservation analysis
    print("1. Creating KINNetwork for conservation analysis...")
    kin_network = KINNetwork(name="Enzyme_KIN")
    print(f"   Created: {kin_network}")
    print()
    
    # Add interactions from multiple structures
    print("2. Adding interactions from protein family structures...")
    
    # Structure 1 interactions
    structure1 = [
        Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8),
        Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9),
        Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.2),
        Interaction("LYS-40-A", "GLU-45-A", "salt_bridge", 3.5),
    ]
    kin_network.add_structure("STRUCT_1", structure1)
    print(f"   Added STRUCT_1 with {len(structure1)} interactions")
    
    # Structure 2 interactions (missing one conserved interaction)
    structure2 = [
        Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.7),
        Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 3.0),
        Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.1),
        # Missing the LYS-GLU salt bridge
    ]
    kin_network.add_structure("STRUCT_2", structure2)
    print(f"   Added STRUCT_2 with {len(structure2)} interactions")
    
    # Structure 3 interactions (with unique interaction)
    structure3 = [
        Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.9),
        Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.8),
        Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.3),
        Interaction("LYS-40-A", "GLU-45-A", "salt_bridge", 3.6),
        Interaction("VAL-50-A", "ILE-55-A", "hydrophobic", 4.5),  # Unique
    ]
    kin_network.add_structure("STRUCT_3", structure3)
    print(f"   Added STRUCT_3 with {len(structure3)} interactions")
    print()
    
    # Find conserved interactions
    print("3. Finding conserved interactions (≥66% conservation)...")
    conserved = kin_network.find_conserved_interactions(min_conservation=0.66)
    print(f"   Found {len(conserved)} conserved interactions:")
    for interaction in conserved:
        print(f"   - {interaction.residue1} <-> {interaction.residue2} "
              f"({interaction.interaction_type}): {interaction.frequency:.0%}")
    print()
    
    # ========================================
    # Part 2: KIF Analysis - Importance
    # ========================================
    print("Part 2: KIF Importance Analysis")
    print("-" * 40)
    print()
    
    # Create a KIFNetwork for trajectory analysis
    print("4. Creating KIFNetwork for trajectory analysis...")
    kif_network = KIFNetwork(name="Enzyme_KIF")
    kif_network.set_target_type("continuous")
    print(f"   Created: {kif_network}")
    print("   Target type: continuous (reaction coordinate)")
    print()
    
    # Simulate trajectory frames
    print("5. Adding MD trajectory frames...")
    np.random.seed(42)
    n_frames = 50
    
    for frame_idx in range(n_frames):
        # Target value (e.g., reaction coordinate)
        target = 5.0 + 3.0 * np.sin(frame_idx * 0.3) + np.random.normal(0, 0.5)
        
        frame_interactions = [
            Interaction("ALA-10-A", "GLY-15-A", "hydrogen_bond", 2.8 + np.random.normal(0, 0.1)),
            Interaction("SER-20-A", "ASP-25-A", "hydrogen_bond", 2.9 + np.random.normal(0, 0.1)),
        ]
        
        # PHE-TRP interaction correlates with target
        if target > 5.5 and np.random.random() > 0.3:
            frame_interactions.append(
                Interaction("PHE-30-A", "TRP-35-A", "hydrophobic", 4.2 + np.random.normal(0, 0.2))
            )
        
        kif_network.add_frame_interactions(frame_interactions, target)
    
    print(f"   Added {n_frames} trajectory frames")
    print()
    
    # Calculate importance scores
    print("6. Calculating interaction importance scores...")
    importance_scores = kif_network.calculate_importance_scores(method="correlation")
    print(f"   Scored {len(importance_scores)} unique interactions")
    
    top_important = kif_network.get_top_interactions(n=5)
    print("   Top 5 most important:")
    for i, (int_id, score) in enumerate(top_important, 1):
        print(f"   {i}. {int_id}: {score:.4f}")
    print()
    
    # ========================================
    # Part 3: Combined Insights
    # ========================================
    print("Part 3: Comparing KIN and KIF Results")
    print("-" * 40)
    print()
    
    # Get conserved interaction identifiers
    conserved_ids = {
        f"{i.residue1}-{i.residue2}-{i.interaction_type}"
        for i in conserved
    }
    
    # Get important interaction identifiers
    important_ids = {int_id for int_id, _ in top_important}
    
    # Find overlap
    overlap = conserved_ids & important_ids
    conserved_only = conserved_ids - important_ids
    important_only = important_ids - conserved_ids
    
    print(f"7. Summary:")
    print(f"   Conserved (KIN): {len(conserved_ids)}")
    print(f"   Important (KIF): {len(important_ids)}")
    print(f"   Both conserved AND important: {len(overlap)}")
    print()
    
    if overlap:
        print("   Interactions that are both conserved and functionally important:")
        for int_id in overlap:
            print(f"   ★ {int_id}")
        print()
    
    if conserved_only:
        print("   Conserved but not dynamically important:")
        for int_id in list(conserved_only)[:3]:
            print(f"   - {int_id}")
        print()
    
    # ========================================
    # Generate Visualizations
    # ========================================
    print("8. Generating visualization scripts...")
    kin_network.visualize("output_kin_conserved.py", format="pymol")
    print("   - output_kin_conserved.py (conserved network)")
    
    kif_network.visualize("output_kif_important.py", format="pymol", top_n=10)
    print("   - output_kif_important.py (important interactions)")
    print()
    
    print("=" * 60)
    print("Combined Analysis Complete!")
    print("=" * 60)
    print()
    print("Key Insights:")
    print("- KIN identified evolutionarily conserved interactions")
    print("- KIF identified functionally important interactions")
    print("- Overlap reveals interactions critical for both structure and function")
    print()


if __name__ == "__main__":
    main()
