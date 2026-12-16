# Combined workflows

Every network is built from the same `ContactResult` objects, so results from
different analyses can be joined: by interaction key for contacts, and by
residue node ID (`NAME-NUMBER-CHAIN`) for residues. These examples combine
KIN, KIF, and WatCon on one system.

## Conserved contacts ranked by importance in a simulation

Contacts conserved across a set of structures, ranked by how strongly they
track a collective variable in a simulation of one of them.

```python
import MDAnalysis as mda
from kinship import KINNetwork, KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

kin = KINNetwork.from_structures(["protein1.pdb", "protein2.pdb", "protein3.pdb"], chain="A")
conserved = kin.find_conserved_interactions(0.7, structure="protein1")

rmsd = extract_rmsd(mda.Universe("protein.prmtop", "trajectory.dcd"))[::10]
kif = KIFNetwork()
kif.add_trajectory("protein.prmtop", "trajectory.dcd", target_values=rmsd, stride=10)
importance = kif.calculate_importance_scores(method="correlation")

# KIF scores are keyed by interaction key, so look up each conserved contact by its key
for interaction in conserved:
    score = importance.get(interaction.key.to_token())
    if score is not None:
        print(f"{interaction.to_string()}: {score:.3f}")
```

A contact matches only when both analyses identify it the same way: the same
residue names, numbers, chains, parts, and type. Use structures and a
topology that share numbering and chain IDs, for example crystal structures
and a simulation started from one of them.

How to read the combination:

| Conservation | Importance | Interpretation |
|---|---|---|
| High | High | A conserved contact that also tracks the change |
| High | Low | A structural scaffold |
| Low | High | A state- or condition-specific contact |

## One trajectory, several collective variables

Analyze the trajectory once, then build one KIF network per collective
variable from the same result. A `KIFNetwork` holds one trajectory, so calling
`add_trajectory` again would replace the first.

```python
import pandas as pd
from kinship import ContactAnalyzer
from kinship.analysis.collective_variables import (
    extract_distance,
    extract_radius_of_gyration,
    extract_rmsd,
)

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
result = ContactAnalyzer(scoring="sigmoid").analyze("protein.prmtop", "trajectory.dcd")

targets = {
    "rmsd": extract_rmsd(universe),
    "rg": extract_radius_of_gyration(universe),
    "lid_distance": extract_distance(universe, "resid 10 and name CA", "resid 50 and name CA"),
}
scores = pd.DataFrame({
    name: KIFNetwork.from_result(result, target_values=values, name=name)
    .calculate_importance_scores(method="correlation")
    for name, values in targets.items()
}).fillna(0.0)

tracks_all = scores[(scores > 0.5).all(axis=1)]
print(f"Contacts with |r| > 0.5 for every variable: {len(tracks_all)}")
```

## Conserved contacts and conserved waters

Protein conservation from KIN and water conservation from WatCon on the same
structures, joined by residue.

```python
from pathlib import Path
from kinship import WatConNetwork

structures = sorted(Path("structures").glob("*.pdb"))

kin = KINNetwork.from_structures([str(path) for path in structures], chain="A")
reference = structures[0].stem
conserved = kin.find_conserved_interactions(0.8, structure=reference)
conserved_residues = {
    endpoint.node_id()
    for interaction in conserved
    for endpoint in (interaction.endpoint1, interaction.endpoint2)
}

watcon = WatConNetwork()
for path in structures:
    watcon.add_structure(path.stem, topology=str(path))
spatial = watcon.analyze_spatial_conservation(min_conservation=0.5)
hydrated = set(watcon.get_per_residue_hydration())

print(f"Conserved water sites: {len(spatial.sites)}")
print(f"Residues in conserved contacts that also contact water: {len(conserved_residues & hydrated)}")
```

KIN numbers conserved contacts in the reference structure. WatCon superposes
every structure onto the first one added, so use the same structure first in
both.

## Saving everything

```python
from pathlib import Path

out = Path("results")
out.mkdir(exist_ok=True)

for structure_id, structure_result in kin.contact_results.items():
    structure_result.save(out / f"kin_{structure_id}.json")
kin.to_dataframe().to_csv(out / "kin_shared.csv", index=False)
result.save(out / "trajectory_contacts.h5")
scores.to_csv(out / "kif_scores_by_variable.csv")

kin.visualize(str(out / "kin_conserved.pml"), structure=reference, min_conservation=0.8)
watcon.visualize(str(out / "watcon_waters.pml"))
```

Saved results can be reloaded and turned back into networks without
recomputing contacts; see [Saving and loading](../user-guide/saving-loading.md).
