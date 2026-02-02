"""
Example: Continuous (Sigmoid) Contact Scoring in KINSHIP

This example demonstrates how to use the sigmoid/continuous scoring approach
from KIF for contact detection. This approach provides smooth, continuous
contact scores instead of binary (0/1) values, which is useful for:

1. Machine learning feature extraction
2. Capturing interaction strength gradients
3. Reducing noise from small distance fluctuations around cutoffs

The sigmoid scoring function is:
    score = sum(1 / (1 + exp(steepness * (distance - midpoint))))

For each atom pair within the cutoff distance.
"""

from pathlib import Path
from kinship.contacts import (
    ContactAnalyzer,
    InteractionType,
    BinaryScorer,
    SigmoidScorer,
)
from kinship.contacts.scorers import get_scorer


def main():
    # Path to test structure
    pdb_file = Path(__file__).parent.parent / "tests" / "1XTS_with_H.pdb"
    
    if not pdb_file.exists():
        print(f"Error: PDB file not found at {pdb_file}")
        return
    
    print("=" * 70)
    print("KINSHIP: Continuous (Sigmoid) vs Binary Contact Scoring")
    print("=" * 70)
    
    # =========================================================================
    # 1. Binary Scoring (KIN-style)
    # =========================================================================
    print("\n1. BINARY SCORING (KIN-style)")
    print("-" * 40)
    
    binary_analyzer = ContactAnalyzer(
        scoring="binary",
        # Default cutoff is 4.5Å for binary scoring
    )
    
    binary_result = binary_analyzer.analyze(str(pdb_file))
    
    print(f"Total interactions detected: {binary_result.n_interactions}")
    print(f"Scoring type: {binary_result.scoring_type}")
    
    # =========================================================================
    # 2. Sigmoid Scoring (KIF-style)
    # =========================================================================
    print("\n2. SIGMOID SCORING (KIF-style)")
    print("-" * 40)
    
    # Create sigmoid scorer with custom parameters
    # - midpoint: distance at which score = 0.5 (default: 4.0Å)
    # - steepness: controls transition sharpness (default: 5.0)
    # - dist_cutoff: maximum distance to consider (default: 6.0Å)
    
    sigmoid_analyzer = ContactAnalyzer(
        scoring="sigmoid",
        midpoint=4.0,
        steepness=5.0,
        dist_cutoff=6.0,
    )
    
    sigmoid_result = sigmoid_analyzer.analyze(str(pdb_file))
    
    print(f"Total interactions detected: {sigmoid_result.n_interactions}")
    print(f"Scoring type: {sigmoid_result.scoring_type}")
    
    # =========================================================================
    # 3. Compare Scorer Behavior
    # =========================================================================
    print("\n3. SCORER BEHAVIOR COMPARISON")
    print("-" * 40)
    
    binary_scorer = BinaryScorer(cutoff=4.5)
    sigmoid_scorer = SigmoidScorer(midpoint=4.0, steepness=5.0, dist_cutoff=6.0)
    
    print("\nDistance  | Binary Score | Sigmoid Score")
    print("-" * 45)
    
    for distance in [2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0]:
        binary_score = binary_scorer.score(distance)
        sigmoid_score = sigmoid_scorer.score(distance)
        print(f"  {distance:.1f}Å    |     {binary_score:.1f}      |     {sigmoid_score:.4f}")
    
    # =========================================================================
    # 4. Interaction Type Distribution
    # =========================================================================
    print("\n4. INTERACTION TYPE DISTRIBUTION")
    print("-" * 40)
    
    def count_by_type(result):
        counts = {}
        for interaction in result.interactions:
            t = interaction.interaction_type.to_string()
            counts[t] = counts.get(t, 0) + 1
        return counts
    
    binary_counts = count_by_type(binary_result)
    sigmoid_counts = count_by_type(sigmoid_result)
    
    print("\nInteraction Type  | Binary | Sigmoid")
    print("-" * 45)
    all_types = sorted(set(binary_counts.keys()) | set(sigmoid_counts.keys()))
    for t in all_types:
        b = binary_counts.get(t, 0)
        s = sigmoid_counts.get(t, 0)
        print(f"  {t:15s} |  {b:4d}  |  {s:4d}")
    
    # =========================================================================
    # 5. Sample Interactions with Scores
    # =========================================================================
    print("\n5. SAMPLE HYDROGEN BONDS")
    print("-" * 40)
    
    hbonds = [i for i in sigmoid_result.interactions 
              if i.interaction_type == InteractionType.HBOND][:10]
    
    print("\nH-bonds detected (showing distance):")
    for hb in hbonds:
        print(f"  {hb.to_string():40s} d={hb.distance:.2f}Å")
    
    # =========================================================================
    # 6. Using Custom Scorers
    # =========================================================================
    print("\n6. CUSTOM SCORER EXAMPLE")
    print("-" * 40)
    
    # Create a very strict sigmoid scorer (sharp transition at 3.5Å)
    strict_scorer = SigmoidScorer(midpoint=3.5, steepness=10.0, dist_cutoff=5.0)
    
    # Create a lenient scorer (gradual transition at 5.0Å)
    lenient_scorer = SigmoidScorer(midpoint=5.0, steepness=3.0, dist_cutoff=8.0)
    
    print("\nComparing custom scorers at various distances:")
    print("Distance  | Strict (3.5Å, k=10) | Lenient (5.0Å, k=3)")
    print("-" * 55)
    
    for distance in [2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0]:
        strict = strict_scorer.score(distance)
        lenient = lenient_scorer.score(distance)
        print(f"  {distance:.1f}Å    |       {strict:.4f}        |       {lenient:.4f}")
    
    # =========================================================================
    # 7. Export to DataFrame for ML
    # =========================================================================
    print("\n7. EXPORT TO DATAFRAME (ML-ready)")
    print("-" * 40)
    
    df = sigmoid_result.to_dataframe()
    print(f"\nDataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 5 interactions:")
    print(df.head())
    
    # =========================================================================
    # 8. Filter by Interaction Type
    # =========================================================================
    print("\n8. FILTER BY INTERACTION TYPE")
    print("-" * 40)
    
    # Get only salt bridges and H-bonds
    specific_types = [InteractionType.SALT_BRIDGE, InteractionType.HBOND]
    filtered_result = sigmoid_result.filter_by_type(specific_types)
    
    print(f"\nFiltered to salt bridges and H-bonds: {filtered_result.n_interactions} interactions")
    
    filtered_counts = count_by_type(filtered_result)
    for t, count in filtered_counts.items():
        print(f"  {t}: {count}")
    
    print("\n" + "=" * 70)
    print("Example complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
