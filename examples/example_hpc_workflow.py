#!/usr/bin/env python
"""
Example: HPC Workflow for Contact Analysis

This example demonstrates how to use KINSHIP's serialization capabilities
for HPC (High-Performance Computing) workflows where trajectory analysis
can be submitted as a job and results loaded later.

Workflow:
1. Submit job: Analyze trajectory and save results
2. Later: Load results for further analysis

Supported formats:
- JSON: Human-readable, good for sharing
- Pickle: Fastest, Python-native
- HDF5: Best for large trajectories, supports compression
"""

from pathlib import Path
import tempfile

from kinship.contacts import (
    ContactAnalyzer,
    ContactResult,
    InteractionType,
    save,
    load,
)


def example_hpc_job_script():
    """
    Example of what would run on HPC as a submitted job.
    
    This could be a SLURM/PBS job script that:
    1. Loads the trajectory
    2. Analyzes all contacts
    3. Saves results to file
    """
    print("=" * 70)
    print("KINSHIP: HPC Job Script Example")
    print("=" * 70)
    
    # In a real HPC job, you would analyze a trajectory:
    # result = analyzer.analyze_trajectory("topology.pdb", "trajectory.dcd")
    
    # For this example, we'll use a static structure
    test_pdb = Path(__file__).parent.parent / "tests" / "1XTS_with_H.pdb"
    
    if not test_pdb.exists():
        print(f"Test file not found: {test_pdb}")
        return None
    
    print(f"\n1. Analyzing structure: {test_pdb.name}")
    print("-" * 50)
    
    # Create analyzer with sigmoid scoring (KIF-style)
    analyzer = ContactAnalyzer(
        scoring="sigmoid",
        midpoint=4.0,
        steepness=5.0,
    )
    
    # Analyze (in real HPC job, this could take hours for long trajectories)
    result = analyzer.analyze(str(test_pdb))
    
    print(f"   Found {result.n_interactions} interactions")
    print(f"   Scoring type: {result.scoring_type}")
    
    # Save results in different formats
    output_dir = Path(tempfile.mkdtemp())
    
    print(f"\n2. Saving results to: {output_dir}")
    print("-" * 50)
    
    # JSON format - human readable
    json_file = output_dir / "contacts.json"
    result.save(json_file)
    json_size = json_file.stat().st_size / 1024
    print(f"   JSON:   {json_file.name} ({json_size:.1f} KB)")
    
    # Pickle format - fastest
    pkl_file = output_dir / "contacts.pkl"
    result.save(pkl_file)
    pkl_size = pkl_file.stat().st_size / 1024
    print(f"   Pickle: {pkl_file.name} ({pkl_size:.1f} KB)")
    
    # HDF5 format - best for large trajectories (compressed)
    try:
        import h5py
        h5_file = output_dir / "contacts.h5"
        result.save(h5_file)
        h5_size = h5_file.stat().st_size / 1024
        print(f"   HDF5:   {h5_file.name} ({h5_size:.1f} KB)")
    except ImportError:
        print("   HDF5:   (h5py not installed, skipping)")
        h5_file = None
    
    return output_dir


def example_post_analysis(output_dir: Path):
    """
    Example of post-analysis after HPC job completes.
    
    This could run on a local machine after downloading results.
    """
    print("\n" + "=" * 70)
    print("KINSHIP: Post-Analysis (after HPC job)")
    print("=" * 70)
    
    # Load results from file
    print("\n1. Loading saved results")
    print("-" * 50)
    
    # Load from JSON
    json_file = output_dir / "contacts.json"
    result = ContactResult.load(json_file)
    print(f"   Loaded from JSON: {result.n_interactions} interactions")
    
    # Or use module-level function
    result2 = load(output_dir / "contacts.pkl")
    print(f"   Loaded from Pickle: {result2.n_interactions} interactions")
    
    # Filter and analyze
    print("\n2. Filtering results")
    print("-" * 50)
    
    # Get only salt bridges
    salt_bridges = result.filter_by_type([InteractionType.SALT_BRIDGE])
    print(f"   Salt bridges: {salt_bridges.n_interactions}")
    
    # Get only hydrogen bonds
    hbonds = result.filter_by_type([InteractionType.HBOND])
    print(f"   Hydrogen bonds: {hbonds.n_interactions}")
    
    # Get strong interactions (high occupancy)
    # For single-frame analysis, all occupancies are 1.0
    # For trajectories, this filters by persistence
    strong = result.filter_by_occupancy(min_occupancy=0.8)
    print(f"   Strong (≥80% occupancy): {strong.n_interactions}")
    
    # Export for further analysis
    print("\n3. Exporting to DataFrame for analysis")
    print("-" * 50)
    
    df = result.to_dataframe()
    print(f"   DataFrame shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    # Summary by interaction type
    print("\n   Interaction type summary:")
    type_counts = df.groupby("interaction_type").size()
    for itype, count in type_counts.items():
        print(f"     {itype}: {count}")
    
    # Show sample interactions
    print("\n   Sample interactions:")
    print(df.head(5).to_string(index=False))


def example_slurm_script():
    """
    Print example SLURM job script for reference.
    """
    slurm_script = '''
#!/bin/bash
#SBATCH --job-name=kinship_contacts
#SBATCH --output=kinship_%j.out
#SBATCH --error=kinship_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Load modules (adjust for your cluster)
module load python/3.10
module load mdanalysis

# Activate virtual environment
source ~/envs/kinship/bin/activate

# Run analysis
python << 'EOF'
from kinship.contacts import ContactAnalyzer

# Analyze trajectory
analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze_trajectory(
    topology="protein.pdb",
    trajectory="trajectory.dcd",
    step=10,  # Every 10th frame for speed
)

# Save results (HDF5 is best for large results)
result.save("contacts_results.h5")

print(f"Saved {result.n_interactions} interactions")
print(f"Analyzed {result.n_frames} frames")
EOF

echo "Job completed!"
'''
    
    print("\n" + "=" * 70)
    print("Example SLURM Job Script")
    print("=" * 70)
    print(slurm_script)


def main():
    """Run the complete HPC workflow example."""
    # Part 1: HPC job (would run on cluster)
    output_dir = example_hpc_job_script()
    
    if output_dir is None:
        print("\nExample requires test file. Showing SLURM script only.")
        example_slurm_script()
        return
    
    # Part 2: Post-analysis (would run locally)
    example_post_analysis(output_dir)
    
    # Show example SLURM script
    example_slurm_script()
    
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("""
Key points for HPC workflows:

1. SAVE FORMATS:
   - result.save("file.h5")   # HDF5: Best for large trajectories
   - result.save("file.pkl")  # Pickle: Fastest for Python-only
   - result.save("file.json") # JSON: Human-readable, portable

2. LOAD RESULTS:
   - result = ContactResult.load("file.h5")
   - result = load("file.h5")  # Module-level function

3. FILTER & ANALYZE:
   - result.filter_by_type([InteractionType.HBOND])
   - result.filter_by_occupancy(min_occupancy=0.5)
   - result.to_dataframe()  # For pandas/ML analysis

4. BEST PRACTICES:
   - Use HDF5 for trajectories (compressed, efficient)
   - Save metadata with results (automatic)
   - Version tracking built-in for compatibility
""")
    
    # Cleanup
    import shutil
    shutil.rmtree(output_dir)
    print(f"\nCleaned up temporary files in {output_dir}")


if __name__ == "__main__":
    main()
