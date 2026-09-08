"""
Example: Loading legacy KIN and KIF contact files.

This example demonstrates how to load contact data from the original
KIN and KIF file formats into KINSHIP's unified ContactResult structure.
"""

from pathlib import Path
from kinship.contacts import (
    load_kin_pdb,
    load_kin_md,
    load_kif,
    load_legacy,
    InteractionType,
)


def main():
    # Path to example files
    example_dir = Path("/Users/dyehorova3/KINSHIP/kin_kif_examples")
    
    # ========================================
    # Loading KIN PDB format
    # ========================================
    print("=" * 60)
    print("Loading KIN PDB format (static structure contacts)")
    print("=" * 60)
    
    kin_pdb_result = load_kin_pdb(example_dir / "KIN_PDB_contacts.txt")
    
    print(f"Loaded {len(kin_pdb_result.interactions)} contacts")
    print(f"Format: {kin_pdb_result.metadata['source_format']}")
    print(f"Scoring type: {kin_pdb_result.metadata['scoring_type']}")
    
    # Show interaction type distribution
    type_counts = {}
    for interaction in kin_pdb_result.interactions:
        t = interaction.interaction_type.value
        type_counts[t] = type_counts.get(t, 0) + 1
    
    print("\nInteraction type distribution:")
    for t, count in sorted(type_counts.items()):
        print(f"  {t}: {count}")
    
    # Show first few contacts
    print("\nFirst 5 contacts:")
    for i, contact in enumerate(kin_pdb_result.interactions[:5]):
        print(f"  {contact.endpoint1.name}{contact.endpoint1.number} - "
              f"{contact.endpoint2.name}{contact.endpoint2.number}: "
              f"{contact.interaction_type.value} ({contact.endpoint1.part}-{contact.endpoint2.part})")
    
    # ========================================
    # Loading KIN MD format  
    # ========================================
    print("\n" + "=" * 60)
    print("Loading KIN MD format (MD trajectory contacts)")
    print("=" * 60)
    
    kin_md_result = load_kin_md(example_dir / "KIN_MD_contacts.csv")
    
    print(f"Loaded {len(kin_md_result.interactions)} contacts")
    print(f"Format: {kin_md_result.metadata['source_format']}")
    
    # ========================================
    # Loading KIF format (continuous scores)
    # ========================================
    print("\n" + "=" * 60)
    print("Loading KIF format (continuous scores from MD)")
    print("=" * 60)
    
    kif_result = load_kif(example_dir / "kif_contacts.csv")
    
    print(f"Loaded {len(kif_result.interactions)} contacts")
    print(f"Number of frames: {kif_result.metadata['n_frames']}")
    print(f"Format: {kif_result.metadata['source_format']}")
    print(f"Scoring type: {kif_result.metadata['scoring_type']}")
    
    # Show score statistics
    print("\nScore statistics per contact (first 5):")
    for col in kif_result.scores.columns[:5]:
        scores = kif_result.scores[col]
        print(f"  {col[:40]}...")
        print(f"    mean={scores.mean():.3f}, std={scores.std():.3f}, "
              f"min={scores.min():.3f}, max={scores.max():.3f}")
    
    # Show occupancy values (calculated from scores)
    print("\nOccupancy values (first 10 contacts):")
    for i, contact in enumerate(kif_result.interactions[:10]):
        print(f"  {contact.endpoint1.name}{contact.endpoint1.number}-"
              f"{contact.endpoint2.name}{contact.endpoint2.number}: "
              f"occupancy={contact.occupancy:.3f}")
    
    # ========================================
    # Auto-detection with load_legacy()
    # ========================================
    print("\n" + "=" * 60)
    print("Using auto-detection with load_legacy()")
    print("=" * 60)
    
    for filename in ["KIN_PDB_contacts.txt", "KIN_MD_contacts.csv", "kif_contacts.csv"]:
        filepath = example_dir / filename
        result = load_legacy(filepath)
        print(f"{filename} -> detected as: {result.metadata['source_format']}")
    
    # ========================================
    # Converting to DataFrame for analysis
    # ========================================
    print("\n" + "=" * 60)
    print("Converting KIF result to DataFrame")
    print("=" * 60)
    
    df = kif_result.to_dataframe()
    print(f"DataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())
    
    # ========================================
    # Filtering by interaction type
    # ========================================
    print("\n" + "=" * 60)
    print("Filtering KIF results by interaction type")
    print("=" * 60)
    
    hbonds = kif_result.filter_by_type([InteractionType.HBOND])
    print(f"H-bonds: {len(hbonds.interactions)} contacts")
    
    hydrophobic = kif_result.filter_by_type([InteractionType.HYDROPHOBIC])
    print(f"Hydrophobic: {len(hydrophobic.interactions)} contacts")
    
    salt_bridges = kif_result.filter_by_type([InteractionType.SALT_BRIDGE])
    print(f"Salt bridges: {len(salt_bridges.interactions)} contacts")
    
    # ========================================
    # Saving loaded legacy data in new format
    # ========================================
    print("\n" + "=" * 60)
    print("Saving legacy data in KINSHIP format")
    print("=" * 60)
    
    # Save KIF result to various formats
    output_dir = Path("/tmp/kinship_legacy_example")
    output_dir.mkdir(exist_ok=True)
    
    kif_result.save(output_dir / "kif_converted.json")
    print(f"Saved to JSON: {output_dir / 'kif_converted.json'}")
    
    kif_result.save(output_dir / "kif_converted.h5")
    print(f"Saved to HDF5: {output_dir / 'kif_converted.h5'}")
    
    print("\nLegacy formats can now be loaded and saved in KINSHIP format!")


if __name__ == "__main__":
    main()
