"""
Example usage of KINSHIP for KIF analysis (conformational changes).

This example demonstrates how to:
1. Create a KIFNetwork for trajectory analysis
2. Add frame-by-frame interactions with target values
3. Calculate importance scores for interactions
4. Identify key residues regulating conformational change
5. Generate visualization scripts
"""

import numpy as np
from kinship import KIFNetwork, Interaction, InteractionType


def make_interaction(res1_name, res1_num, res2_name, res2_num, interaction_type, distance):
    return Interaction(
        res1_name=res1_name, res1_num=res1_num,
        res2_name=res2_name, res2_num=res2_num,
        interaction_type=interaction_type, distance=distance,
        chain1="A", chain2="A",
    )

def main():
    print("=" * 60)
    print("KINSHIP Example: KIF Analysis (Conformational Changes)")
    print("=" * 60)
    print()
    
    # Create a KIFNetwork for trajectory analysis
    print("1. Creating KIFNetwork for trajectory analysis...")
    network = KIFNetwork(name="PTP1B_KIF")
    print(f"   Created: {network}")
    print()
    
    # Set target type (categorical for open/closed states)
    print("2. Setting target variable type...")
    network.set_target_type("categorical")
    print("   Target type: categorical (open/closed states)")
    print()
    
    # Simulate adding interactions from MD trajectory frames
    print("3. Adding frame interactions from MD trajectory...")
    
    np.random.seed(42)  # For reproducibility
    
    # Simulate 100 frames with different states
    n_frames = 100
    
    for frame_idx in range(n_frames):
        # Assign state based on frame (first 40 are "closed", rest are "open")
        state = "closed" if frame_idx < 40 else "open"
        
        # Create frame interactions
        # Some interactions are state-specific
        frame_interactions = []
        
        # Common interactions (present in all frames)
        frame_interactions.append(
            make_interaction("ALA", 10, "GLY", 15, InteractionType.HBOND, 2.8 + np.random.normal(0, 0.1))
        )
        
        # State-specific interactions
        if state == "closed":
            # These interactions are more common in closed state
            if np.random.random() > 0.2:  # 80% presence in closed
                frame_interactions.append(
                    make_interaction("SER", 20, "ASP", 25, InteractionType.HBOND, 2.9 + np.random.normal(0, 0.1))
                )
            if np.random.random() > 0.3:  # 70% presence in closed
                frame_interactions.append(
                    make_interaction("LYS", 40, "GLU", 45, InteractionType.SALT_BRIDGE, 3.5 + np.random.normal(0, 0.2))
                )
        else:  # open state
            # These interactions are more common in open state
            if np.random.random() > 0.2:  # 80% presence in open
                frame_interactions.append(
                    make_interaction("PHE", 30, "TRP", 35, InteractionType.HYDROPHOBIC, 4.2 + np.random.normal(0, 0.2))
                )
            if np.random.random() > 0.3:  # 70% presence in open
                frame_interactions.append(
                    make_interaction("VAL", 50, "ILE", 55, InteractionType.HYDROPHOBIC, 4.5 + np.random.normal(0, 0.2))
                )
        
        # Add random noise interactions
        if np.random.random() > 0.7:
            frame_interactions.append(
                make_interaction("GLY", 60, "ALA", 65, InteractionType.HBOND, 3.0 + np.random.normal(0, 0.3))
            )
        
        network.add_frame_interactions(frame_interactions, state)
    
    print(f"   Added {n_frames} frames with state labels")
    print()
    
    # Calculate importance scores
    print("4. Calculating interaction importance scores...")
    importance_scores = network.calculate_importance_scores(method="chisquare")
    print(f"   Calculated importance for {len(importance_scores)} unique interactions")
    print()
    
    # Get top interactions
    print("5. Top 10 most important interactions:")
    top_interactions = network.get_top_interactions(n=10)
    for i, (interaction_id, score) in enumerate(top_interactions, 1):
        print(f"   {i}. {interaction_id}: score={score:.4f}")
    print()
    
    # Calculate residue importance
    print("6. Calculating per-residue importance...")
    residue_importance = network.calculate_residue_importance()
    sorted_residues = sorted(residue_importance.items(), key=lambda x: x[1], reverse=True)
    print("   Top 5 most important residues:")
    for i, (residue, score) in enumerate(sorted_residues[:5], 1):
        print(f"   {i}. {residue}: score={score:.4f}")
    print()
    
    # Perform full analysis
    print("7. Performing complete KIF analysis...")
    results = network.analyze()
    print(f"   Analysis complete:")
    print(f"   - Number of frames: {results['num_frames']}")
    print(f"   - Unique interactions: {results['num_unique_interactions']}")
    print(f"   - Target type: {results['target_type']}")
    print()
    
    # Generate visualization
    print("8. Generating PyMOL visualization script...")
    network.visualize("output_kif_visualization.py", format="pymol", top_n=10)
    print("   Saved to: output_kif_visualization.py")
    print()
    
    print("=" * 60)
    print("KIF Analysis Complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("- Load a PDB structure in PyMOL")
    print("- Run the generated script: @output_kif_visualization.py")
    print("- The key interactions will be highlighted on the structure")
    print()


if __name__ == "__main__":
    main()
