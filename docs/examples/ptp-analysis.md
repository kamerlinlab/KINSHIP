# PTP Phosphatase Analysis Example

This example demonstrates a complete KINSHIP workflow analyzing three PTP (Protein Tyrosine Phosphatase) structures with a phosphotyrosine (PTR) ligand.

## Overview

We'll analyze:

- **SsoPTP**: PTP from *Sulfolobus solfataricus*
- **TkPTP**: PTP from *Thermococcus kodakarensis*
- **VHZ**: Human VH1-related phosphatase

Goals:

1. Detect protein-protein contacts in each structure
2. Analyze protein-ligand interactions using AP-Net
3. Find evolutionarily conserved contacts using MSA alignment
4. Generate PyMOL visualizations

## Setup

```python
from pathlib import Path
import pandas as pd

from kinship.contacts import ContactAnalyzer, InteractionType
from kinship.ligand import LigandInteractionAnalyzer
from kinship.kin import KINNetwork
from kinship.visualization import export_contact_result_to_pymol
```

## Step 1: Analyze Individual Structures

### Contact Analysis

```python
# Define structures
pdb_files = [
    Path("SsoPTP_PTR.pdb"),
    Path("TkPTP_PTR.pdb"),
    Path("VHZ_PTR.pdb"),
]

# Create contact analyzer (exclude VDW for cleaner results)
contact_analyzer = ContactAnalyzer(
    scoring="binary",
    interaction_types=[
        InteractionType.SALT_BRIDGE,
        InteractionType.HBOND,
        InteractionType.HYDROPHOBIC,
        InteractionType.PI_PI,
        InteractionType.CATION_PI,
    ],
)

# Analyze each structure
results = {}
for pdb in pdb_files:
    result = contact_analyzer.analyze(str(pdb), fast=False)
    results[pdb.stem] = result
    
    # Print summary
    print(f"\n{pdb.stem}:")
    print(f"  Total contacts: {result.n_interactions}")
    
    from collections import Counter
    types = Counter(i.interaction_type.to_string() for i in result.interactions)
    for t, c in types.most_common():
        print(f"    {t}: {c}")
```

**Output:**
```
SsoPTP_PTR:
  Total contacts: 192
    hbond: 121
    hydrophobic: 60
    saltbridge: 8
    pipi: 3

TkPTP_PTR:
  Total contacts: 198
    hbond: 115
    hydrophobic: 70
    saltbridge: 11
    pipi: 2

VHZ_PTR:
  Total contacts: 67
    hydrophobic: 56
    saltbridge: 8
    pipi: 3
```

## Step 2: Ligand Interaction Analysis

```python
ligand_analyzer = LigandInteractionAnalyzer()

# Analyze protein-ligand interactions
ligand_results = {}
for pdb in pdb_files:
    pl_result = ligand_analyzer.analyze_pdb(
        str(pdb),
        ligand_resname="PTR",
        protein_chain="A",
        binding_site_radius=6.0,
    )
    ligand_results[pdb.stem] = pl_result
    
    # Filter close contacts
    close = [ri for ri in pl_result.residue_interactions if ri.distance <= 5.0]
    
    print(f"\n{pdb.stem} Ligand Interactions:")
    print(f"  Close contacts (≤5Å): {len(close)}")
    print(f"  Total energy: {pl_result.total_energy:.2f} kcal/mol")
    
    # Top interactions
    print("  Top 5 by energy:")
    for ri in sorted(close, key=lambda x: x.total_energy)[:5]:
        res_num = ri.residue_id.split('-')[1]
        print(f"    Res {res_num}: {ri.total_energy:.2f} kcal/mol "
              f"(Elst:{ri.elst:.1f}, Disp:{ri.disp:.1f})")
```

**Output:**
```
SsoPTP_PTR Ligand Interactions:
  Close contacts (≤5Å): 11
  Total energy: -18.79 kcal/mol
  Top 5 by energy:
    Res 102: -5.23 kcal/mol (Elst:-3.8, Disp:-1.2)
    Res 97: -4.15 kcal/mol (Elst:-1.2, Disp:-2.8)
    Res 99: -2.67 kcal/mol (Elst:-1.9, Disp:-0.6)
    Res 100: -2.34 kcal/mol (Elst:-1.5, Disp:-0.7)
    Res 70: -1.89 kcal/mol (Elst:-1.1, Disp:-0.6)
```

## Step 3: Conservation Analysis with MSA

```python
# Analyze each structure and align chain A sequences with MUSCLE
kin = KINNetwork.from_structures(
    pdb_files,
    chain="A",
    verbose=True,
    contact_analyzer_config={
        "scoring": "binary",
        "interaction_types": [
            InteractionType.SALT_BRIDGE,
            InteractionType.HBOND,
            InteractionType.HYDROPHOBIC,
            InteractionType.PI_PI,
            InteractionType.CATION_PI,
        ],
    },
)

# Print summary
print(kin.summary(min_structures=2))  # Contact in ≥2 structures = "shared"
```

**Output:**
```
Shared Network Analysis Summary
========================================
Structures analyzed: 3
  - SsoPTP_PTR: 192 contacts
  - TkPTP_PTR: 198 contacts
  - VHZ_PTR: 67 contacts

Conservation threshold: 2 structures
Shared contacts found: 100
  - Present in ≥80% of structures: 14
  - Present in ≥50% of structures: 100

Top 10 most conserved contacts:
  1. MSA(34, 39) - hydrophobic (3/3 structures)
  2. MSA(42, 70) - hydrophobic (3/3 structures)
  3. MSA(43, 91) - hydrophobic (3/3 structures)
  ...
```

### Getting Conserved Contacts

```python
# Get contacts in all 3 structures
conserved = [c for c in kin.shared_contacts() if c.conservation_score >= 0.99]
print(f"\nContacts conserved in all 3 structures: {len(conserved)}")

for contact in conserved[:5]:
    print(f"  MSA({contact.msa_pos1}, {contact.msa_pos2}): "
          f"{contact.get_dominant_type()}")
    print(f"    PDB positions: {contact.pdb_positions}")

# The same contacts as Interaction objects in SsoPTP numbering
sso_conserved = kin.find_conserved_interactions(0.99, structure="SsoPTP_PTR")
```

## Step 4: Visualization

### Export Conserved Network

```python
# Export conserved contacts to PyMOL
kin.to_pymol(
    structure="SsoPTP_PTR",
    output_path="SsoPTP_conserved.pml",
    mode="conserved",
    min_conservation=0.99,
)
print("Exported: SsoPTP_conserved.pml")
```

### Export Full Network with Ligand

```python
def export_full_network_with_ligand(pp_result, pl_result, output_path,
                                     ligand_resname="PTR", 
                                     binding_site_only=True):
    """Export combined PP + ligand network."""
    
    # Identify binding site residues
    binding_site = set()
    for ri in pl_result.residue_interactions:
        if ri.distance <= 5.0:
            res_num = int(ri.residue_id.split('-')[1])
            binding_site.add(res_num)
    
    lines = [
        "# KINSHIP Full Network",
        f"# Binding site residues: {sorted(binding_site)}",
        "",
    ]
    
    # PP contacts (filtered to binding site)
    pp_idx = 1
    for interaction in pp_result.interactions:
        if binding_site_only:
            if (interaction.endpoint1.number not in binding_site and
                interaction.endpoint2.number not in binding_site):
                continue
        
        # Color by type
        colors = {
            'hbond': 'blue', 'saltbridge': 'yellow',
            'hydrophobic': 'red', 'pipi': 'green',
        }
        int_type = interaction.interaction_type.to_string()
        color = colors.get(int_type, 'gray')
        
        lines.append(f"distance pp_{pp_idx}, "
                    f"resi {interaction.endpoint1.number} and name CA, "
                    f"resi {interaction.endpoint2.number} and name CA")
        lines.append(f"set dash_color, {color}, pp_{pp_idx}")
        pp_idx += 1
    
    # Ligand contacts
    lines.append("\n# Ligand contacts")
    lig_idx = 1
    for ri in pl_result.residue_interactions:
        if ri.distance > 5.0:
            continue
        
        # Color by SAPT component
        if abs(ri.elst) > abs(ri.disp) and ri.elst < -0.5:
            color = "blue"
        elif abs(ri.disp) > abs(ri.elst):
            color = "orange"
        else:
            color = "cyan"
        
        res_num = ri.residue_id.split('-')[1]
        lines.append(f"distance lig_{lig_idx}, "
                    f"resn {ligand_resname} and name CZ, "
                    f"resi {res_num} and name CA")
        lines.append(f"set dash_color, {color}, lig_{lig_idx}")
        lig_idx += 1
    
    # Finalize
    lines.extend([
        "",
        "group PP_Contacts, pp_*",
        "group Ligand_Contacts, lig_*",
        "hide labels",
        f"show sticks, resn {ligand_resname}",
        f"color yellow, resn {ligand_resname}",
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

# Export
export_full_network_with_ligand(
    results["SsoPTP_PTR"],
    ligand_results["SsoPTP_PTR"],
    "SsoPTP_full_network.pml",
)
print("Exported: SsoPTP_full_network.pml")
```

## Step 5: Save Results

### CSV Export

```python
# Combine all PP contacts
all_contacts = []
for name, result in results.items():
    df = result.to_dataframe()
    df['structure'] = name
    all_contacts.append(df)

pp_df = pd.concat(all_contacts, ignore_index=True)
pp_df.to_csv("ptp_protein_contacts.csv", index=False)
print(f"Saved: ptp_protein_contacts.csv ({len(pp_df)} rows)")

# Save shared network
shared_df = kin.to_dataframe(min_structures=2)
shared_df.to_csv("ptp_conserved_contacts.csv", index=False)
print(f"Saved: ptp_conserved_contacts.csv ({len(shared_df)} rows)")
```

## Summary

This analysis identified:

- **14 contacts conserved across all 3 PTPs** (using MSA alignment)
- **100 contacts shared by at least 2 structures**
- Key binding site residues interacting with PTR ligand
- Energy decomposition showing electrostatic vs hydrophobic contributions

The results can be visualized in PyMOL:

```bash
# In PyMOL
load SsoPTP_PTR.pdb
@SsoPTP_conserved.pml     # Conserved contacts only
@SsoPTP_full_network.pml  # Full network with ligand
```

## Complete Script

The full analysis script is available at:
`kinship/kin_kif_examples/analyze_ptp_interactions.py`

Run with:
```bash
cd KINSHIP
python kin_kif_examples/analyze_ptp_interactions.py
```
