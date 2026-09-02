"""
Example usage of KINSHIP combining KIN and KIF analyses.

This example demonstrates how to:
1. Use KINNetwork for conservation analysis across structures
2. Use KIFNetwork for importance analysis across trajectory frames
3. Compare conserved interactions with dynamically important ones
4. Identify residues that are both conserved and functionally important
"""

import numpy as np
from kinship import KINNetwork, KIFNetwork, Interaction, InteractionType


def make_interaction(res1_name, res1_num, res2_name, res2_num, interaction_type, distance):
    """Create an interaction using the current KINSHIP data model."""
    return Interaction(
        res1_name=res1_name,
        res1_num=res1_num,
        res2_name=res2_name,
        res2_num=res2_num,
        interaction_type=interaction_type,
        res1_part="sc",
        res2_part="sc",
        distance=distance,
        chain1="A",
        chain2="A",
    )


def interaction_id(value):
    """Return the identifier format used by KIF importance scores."""
    return (
        f"{value.res1_name}-{value.res1_num}-{value.chain1}-"
        f"{value.res2_name}-{value.res2_num}-{value.chain2}-"
        f"{value.interaction_type.to_string()}"
    )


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
        make_interaction("ALA", 10, "GLY", 15, InteractionType.HBOND, 2.8),
        make_interaction("SER", 20, "ASP", 25, InteractionType.HBOND, 2.9),
        make_interaction("PHE", 30, "TRP", 35, InteractionType.HYDROPHOBIC, 4.2),
        make_interaction("LYS", 40, "GLU", 45, InteractionType.SALT_BRIDGE, 3.5),
    ]
    kin_network.add_structure("STRUCT_1", structure1)
    print(f"   Added STRUCT_1 with {len(structure1)} interactions")
    
    # Structure 2 interactions (missing one conserved interaction)
    structure2 = [
        make_interaction("ALA", 10, "GLY", 15, InteractionType.HBOND, 2.7),
        make_interaction("SER", 20, "ASP", 25, InteractionType.HBOND, 3.0),
        make_interaction("PHE", 30, "TRP", 35, InteractionType.HYDROPHOBIC, 4.1),
        # Missing the LYS-GLU salt bridge
    ]
    kin_network.add_structure("STRUCT_2", structure2)
    print(f"   Added STRUCT_2 with {len(structure2)} interactions")
    
    # Structure 3 interactions (with unique interaction)
    structure3 = [
        make_interaction("ALA", 10, "GLY", 15, InteractionType.HBOND, 2.9),
        make_interaction("SER", 20, "ASP", 25, InteractionType.HBOND, 2.8),
        make_interaction("PHE", 30, "TRP", 35, InteractionType.HYDROPHOBIC, 4.3),
        make_interaction("LYS", 40, "GLU", 45, InteractionType.SALT_BRIDGE, 3.6),
        make_interaction("VAL", 50, "ILE", 55, InteractionType.HYDROPHOBIC, 4.5),  # Unique
    ]
    kin_network.add_structure("STRUCT_3", structure3)
    print(f"   Added STRUCT_3 with {len(structure3)} interactions")
    print()
    
    # Find conserved interactions
    print("3. Finding conserved interactions (≥66% conservation)...")
    conserved = kin_network.find_conserved_interactions(min_conservation=0.66)
    print(f"   Found {len(conserved)} conserved interactions:")
    for interaction in conserved:
        print(
            f"   - {interaction.res1_name}-{interaction.res1_num}-{interaction.chain1} <-> "
            f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2} "
            f"({interaction.interaction_type}): {interaction.occupancy:.0%}"
        )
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
                make_interaction("ALA", 10, "GLY", 15, InteractionType.HBOND, 2.8 + np.random.normal(0, 0.1)),
                make_interaction("SER", 20, "ASP", 25, InteractionType.HBOND, 2.9 + np.random.normal(0, 0.1)),
        ]
        
        # PHE-TRP interaction correlates with target
        if target > 5.5 and np.random.random() > 0.3:
            frame_interactions.append(
                make_interaction("PHE", 30, "TRP", 35, InteractionType.HYDROPHOBIC, 4.2 + np.random.normal(0, 0.2))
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
    conserved_ids = {interaction_id(value) for value in conserved}
    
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
