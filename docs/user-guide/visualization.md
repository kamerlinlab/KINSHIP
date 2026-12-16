# Visualization

KINSHIP draws its results as PyMOL scripts: one dash per contact and one
sphere per residue, sized by a score such as occupancy, conservation, or
importance. Every network has a `visualize()` method that writes these
scripts, and the export functions in `kinship.visualization` write them from
any list of contacts. Load the structure in PyMOL, then run the scripts.

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import write_dual_pymol

result = ContactAnalyzer().analyze("protein.pdb")
paths = write_dual_pymol("network.pml", interactions=result.interactions)
print(paths)
# [visualization/network_occupancy_interactions.pml,
#  visualization/network_occupancy_residues.pml]
```

## Loading scripts in PyMOL

Load the structure the contacts came from, then run each script with `@`:

```text
load protein.pdb
@visualization/network_occupancy_interactions.pml
@visualization/network_occupancy_residues.pml
```

Paths are relative to PyMOL's working directory; use `cd` in PyMOL first,
or give the full path. **File > Run Script** does the same.

!!! warning "Load the prepped file when chains were assigned"
    When the input had atoms without chain IDs, KINSHIP assigned chains and
    analyzed `<stem>_prepped.pdb` (or `_prepped.pqr`), written beside the
    input; its path is in `result.metadata["prepped_pdb"]`. The scripts select
    residues by chain, so load that file, not the original. Otherwise the
    selections match nothing and the dashes are missing. See
    [Chain IDs and prepped files](../getting-started/preparing-inputs.md#chain-ids-and-prepped-files).

For a trajectory, load a structure of the system, such as the first frame
or the prepped file. The scripts select atoms by residue and atom name, so
any frame works; the score in each dash is for the whole trajectory.

Anchors:

| Endpoint | Dash end and sphere |
|---|---|
| Protein residue | CA |
| Nucleic-acid residue | C4' |
| Water | the water oxygen |
| Clustered water site (`WCL`) | a pseudoatom at the site center |
| Ligand | the ligand atom that formed the contact, when recorded; otherwise a hidden pseudoatom `lig_NAME_NUM_CHAIN` at the center of its heavy atoms |

## What visualize() writes

`visualize("foo.pml")` writes into a `visualization/` folder beside the path
given (`results/foo.pml` writes into `results/visualization/`). The score name
is in each file name and on the first line of each script, so the scripts of
different networks do not overwrite each other.

| Method | Files in `visualization/` | Dash and sphere size |
|---|---|---|
| `KINNetwork.visualize(path, min_conservation=None, structure=None)` | `foo_kin_conservation_interactions.pml`, `foo_kin_conservation_residues.pml` | Fraction of structures with the contact |
| `KIFNetwork.visualize(path, top_n=20)` | `foo_kif_importance_interactions.pml`, `foo_kif_importance_residues.pml` | Contact importance; spheres show residue importance |
| `WatConNetwork.visualize(path, min_score=0.0)` | `foo_watcon_importance_*.pml` after `calculate_water_importance_scores()`, else `foo_watcon_occupancy_*.pml` | Importance, or occupancy |
| `ProteinPathNetwork.visualize(path, ...)` | `foo_occupancy_interactions.pml` (or `_communication_` with `sinks=`, `_pairs_` with `pairs=`) and one residues file per metric | Betweenness and degree; see [PPN](protein-path.md) |
| `LigandInteractionResult.visualize(path)` | `foo_sapt_elst.pml`, `_exch`, `_ind`, `_disp`, `_total` | SAPT0 energy colors |
| `NetworkOperationResult.visualize(path)` | the one file `path`, as given | Occupancy |

Each returns the paths it wrote (a dict by component for the SAPT scripts),
except `NetworkOperationResult.visualize`. `color_by_type=False` draws every
dash red. `ligand_color_by` is described [below](#sapt0-energies).

```python
import MDAnalysis as mda
from kinship.kif import KIFNetwork
from kinship.analysis.collective_variables import extract_rmsd

universe = mda.Universe("protein.prmtop", "trajectory.dcd")
rmsd = extract_rmsd(universe)

kif = KIFNetwork("md")
kif.add_trajectory("protein.prmtop", "trajectory.dcd", target_values=rmsd)
print(kif.visualize("results/kif.pml", top_n=20))
# [results/visualization/kif_kif_importance_interactions.pml,
#  results/visualization/kif_kif_importance_residues.pml]
```

For a KIN network aligned by sequence, `structure=` is required: contacts are
drawn in that structure's numbering, and contacts it lacks are drawn on its
residues at the same MSA columns. Load that structure.

```python
from pathlib import Path
from kinship.kin import KINNetwork

pdb_files = sorted(Path("structures").glob("*.pdb"))[:3]
kin = KINNetwork.from_structures(pdb_files, chain="A")
reference = pdb_files[0].stem   # structures are named after their file stems

# Contacts in at least 80% of the structures, in the reference's numbering
kin.visualize("conserved.pml", structure=reference, min_conservation=0.8)
# Every contact
kin.visualize("shared.pml", structure=reference, min_conservation=0.0)
```

## Interaction dashes and residue spheres

### write_dual_pymol

`write_dual_pymol` is what every `visualize()` calls. It writes the dash
script and a sphere script, and returns their paths.

| Argument | Meaning |
|---|---|
| `output_path` | `foo.pml` writes `visualization/foo_<score_name>_interactions.pml` and `..._residues.pml` |
| `interactions` | Contacts to draw |
| `scores` | `{interaction key or label: score}` for dash size; default occupancy |
| `residue_scores` | `{endpoint or "NAME-NUM-CHAIN": score}` for spheres; default each endpoint's best contact score |
| `residue_score_files` | `{label: residue_scores}`: one sphere script per entry, `foo_<label>_residues.pml` |
| `min_score` | Leave out contacts scoring below this (occupancy or importance) |
| `color_by_type` | Color dashes by type (default) or all red |
| `score_name` | Name in the file names and script header (default `occupancy`) |
| `residue_categories`, `category_colors`, `category_scales` | Label spheres, color each label, fix sizes; see the next section |
| `ligand_color_by` | `"type"` or a SAPT0 component; see [below](#sapt0-energies) |
| `write_interactions` | A function that writes the dash script itself, in place of `interactions` |

For a trajectory, dashes and spheres follow occupancy. `min_score` drops rare
contacts:

```python
from kinship.contacts import ContactAnalyzer
from kinship.visualization import write_dual_pymol

analyzer = ContactAnalyzer(scoring="sigmoid")
trajectory_result = analyzer.analyze("protein.prmtop", "trajectory.dcd")

# Thicker = higher occupancy; leave out contacts below 0.3
write_dual_pymol(
    "weighted_network.pml",
    interactions=trajectory_result.interactions,
    min_score=0.3,
)
```

### export_interactions_to_pymol

Writes only the dashes, to the path given (no `visualization/` folder):

```python
from kinship.core.interaction_types import InteractionType
from kinship.visualization import export_interactions_to_pymol

export_interactions_to_pymol(result.interactions, "network.pml")

# Only hydrogen bonds and salt bridges
strong = result.filter_by_type([InteractionType.HBOND, InteractionType.SALT_BRIDGE])
export_interactions_to_pymol(strong.interactions, "strong_contacts.pml")
```

Options are `scores`, `min_score`, `color_by_type`, `score_name`,
`ligand_color_by`, and `sapt_scale`. Dash radius runs from 0.05 to 0.3 Å.
Scores of different kinds (explicit scores, ligand energies, water
importance, occupancy) are each rescaled on their own, so kcal/mol is never
compared with a fraction of frames.

Dashes are grouped so each set can be toggled in PyMOL:

| Group | Contains |
|---|---|
| `Solute_Interactions` | Protein, nucleic-acid, and ligand contacts with each other (`interaction1`, `interaction2`, ...) |
| `Water_Interactions` | Every contact with a water or water site (`water_interaction1`, ...), and the site spheres (`wcl_*`) |
| `All_Interactions` | Both groups |

In PyMOL, `disable Water_Interactions` hides the water network and leaves the
rest. Each dash has a comment line in the script with its score and contact
key.

### export_residue_spheres_to_pymol

Draws one sphere per residue, sized by a score. Keys are endpoints or
`NAME-NUM-CHAIN` strings (the node ids of `to_networkx()`):

```python
from kinship.kin import KINNetwork
from kinship.visualization import export_residue_spheres_to_pymol

network = KINNetwork.from_result(result)
degree = dict(network.to_networkx().degree())
top = dict(sorted(degree.items(), key=lambda item: -item[1])[:10])

export_residue_spheres_to_pymol(
    degree,
    "degree_spheres.pml",
    score_name="degree",
    categories={node: "hub" for node in top},
    category_colors={"hub": "#2a9d8f"},
)
```

| Argument | Meaning |
|---|---|
| `min_scale`, `max_scale` | Range the scores are rescaled to (default 0 to 1). A sphere's radius is its scale × 1.7 Å on every anchor, so the same score is the same size on a CA, a water oxygen, or a site |
| `categories` | `{key: label}`. Labeled spheres join a `<label>_residues` selection |
| `category_colors` | `{label: color}`: PyMOL color names or `#rrggbb` |
| `category_scales` | `{label: scale}`: fixed size for that label, left out of the rescaling |

Unlabeled spheres are red. `sele All_Spheres` selects every sphere. Ligands
get no sphere; their contacts are drawn as dashes.

### export_graph_paths_to_pymol

Draws residue paths through a graph, each path as its own group:

```python
from kinship.visualization import export_graph_paths_to_pymol

graph = network.to_networkx()
nodes = sorted(graph.degree, key=lambda item: -item[1])
hub, other = nodes[0][0], nodes[5][0]
path = network.get_shortest_path(hub, other)

export_graph_paths_to_pymol(graph, [path], "paths.pml", path_labels=["hub to neighbor"])
```

Each path is a group `path_0001`, `path_0002`, ... inside `All_Paths`.
Contact hops keep their type color; covalent (peptide-bond) hops are black;
a hop that is neither is gray. Paths start disabled (`disable_paths=True`);
in PyMOL, `enable path_0001` shows one. The comment above each group lists
its residues and hop count. `ProteinPathNetwork.visualize` uses this for its
communication and residue-pair paths.

## Water networks

`WatConNetwork.visualize` draws water contacts and solute contacts in their
separate groups. Clustered water sites are white spheres (`wcl_<id>`)
whatever their score; individual waters are drawn on their oxygen.

```python
from kinship.watcon import WatConNetwork

watcon = WatConNetwork("p_loop")
watcon.add_trajectory(
    "protein.prmtop",
    "trajectory.dcd",
    target_values=rmsd,
    water_mode="clustered",
    active_region="protein and resid 7-13",
)
print(watcon.visualize("results/waters.pml"))
# [results/visualization/waters_watcon_occupancy_interactions.pml,
#  results/visualization/waters_watcon_occupancy_residues.pml]
```

After `calculate_water_importance_scores()`, the same call writes
`waters_watcon_importance_*.pml`, sized by importance. See
[WatCon](watcon.md#pymol-output).

## SAPT0 energies

`LigandInteractionResult.visualize()` colors residues and ligand atoms by
AP-Net SAPT0 energy, one script per component, from red (attractive) through
gray to blue (repulsive). It calls `export_sapt_to_pymol`. See
[Ligands](ligands.md) for running AP-Net and reading these figures.

```python
from kinship.ligand import LigandInteractionAnalyzer

energies = LigandInteractionAnalyzer().analyze_pdb("complex.pdb", ligand_resname="LIG")
paths = energies.visualize("results/site.pml", scale=5.0)
# results/visualization/site_sapt_{elst,exch,ind,disp,total}.pml
```

Dashes for contacts that carry SAPT0 energies (AP-Net contacts merged into a
geometric result) can use the same color scale: pass
`ligand_color_by="elst"`, `"exch"`, `"ind"`, `"disp"`, or `"total"` to
`write_dual_pymol`, `export_interactions_to_pymol`, or a network's
`visualize()`. Other contacts keep their type color.

## Colors

Dash colors come from `INTERACTION_COLORS` in
`kinship.visualization.pymol_export`:

| Interaction type | Key | Color |
|---|---|---|
| Hydrogen bond | `hbond` | blue |
| Salt bridge | `saltbridge` | yellow |
| Hydrophobic | `hydrophobic` | red |
| π–π stacking | `pipi` | green |
| Cation–π | `cationpi` | purple |
| Halogen bond | `halogenbond` | orange |
| Metal coordination | `metal` | magenta |
| Base pair | `basepair` | cyan |
| Base stacking | `basestacking` | forest |
| Van der Waals | `vdw` | gray |

A type not in the table is drawn red. Water sites are always white. Ligand
dashes with `ligand_color_by` set use the SAPT0 scale instead.

The table is read each time a script is written, so changing it changes the
colors of the scripts written after, for the rest of the Python session. For
example, a color-blind-friendly set:

```python
from kinship.visualization.pymol_export import INTERACTION_COLORS

INTERACTION_COLORS.update({
    "hbond": "blue",
    "saltbridge": "marine",
    "hydrophobic": "orange",
    "pipi": "forest",
    "cationpi": "violet",
    "vdw": "gray50",
})
write_dual_pymol("colorblind.pml", interactions=result.interactions)
```

## Figure settings

Every script starts with commented suggestions. Typical settings for a
figure, typed in PyMOL after the scripts:

```text
bg_color white
set ray_opaque_background, 0
set antialias, 2
set ray_shadows, 0
set cartoon_color, grey90
hide labels
```

## Many structures

```python
from pathlib import Path
from kinship.contacts import ContactAnalyzer
from kinship.visualization import write_dual_pymol

analyzer = ContactAnalyzer()
for pdb in sorted(Path("structures").glob("*.pdb")):
    structure_result = analyzer.analyze(str(pdb))
    paths = write_dual_pymol(pdb.with_suffix(".pml"), interactions=structure_result.interactions)
    print(f"{pdb.name}: {[str(path) for path in paths]}")
```

Each structure's scripts go to `structures/visualization/<name>_occupancy_*.pml`.

## See also

- [Network operations](network-operations.md): differences between networks, and graph metrics
- [WatCon](watcon.md): water networks
- [Ligands](ligands.md): AP-Net energies
- [API: visualization](../api/visualization.md)
