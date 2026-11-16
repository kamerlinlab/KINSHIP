# Saving and Loading

Contact analysis of a long trajectory can take hours, while the analyses that
follow (filtering, KIN, KIF, WatCon, plots) take seconds and are often
repeated. Save the `ContactResult` once and load it whenever you need it. This
page covers KINSHIP's own result files, the batch-job pattern built on them,
and reading contact files written by the original KIN and KIF programs.

```python
from kinship import ContactAnalyzer, ContactResult

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze("protein.prmtop", "trajectory.dcd", stride=10, verbose=False)

result.save("contacts.h5")

loaded = ContactResult.load("contacts.h5")
print(f"{loaded.n_interactions} contacts over {loaded.n_frames} frames")
```

## File formats

The format follows the file extension:

| Extension | Format | Use |
|---|---|---|
| `.h5`, `.hdf5` | HDF5, gzip-compressed | Large trajectory results. Needs `h5py` (`pip install h5py`) |
| `.pkl`, `.pickle` | Python pickle | Smallest and fastest; read only with Python. Load pickles only from sources you trust |
| `.json` | JSON | Human-readable; the largest files |

Every format stores the contacts, the per-frame scores, `scoring_type`,
`source_file`, `metadata`, and any extra score channels (such as AP-Net
energies), so a loaded result behaves like the original. A file written by a
different KINSHIP file-format version loads with a warning.

For a file with another extension, pass the format name:

```python
result.save("contacts.out", format="hdf5")      # "json", "pickle", or "hdf5"
same = ContactResult.load("contacts.out", format="hdf5")
```

The same functions are available as `save(result, path)` and `load(path)` in
`kinship.core.serialization`.

### Tables for other programs

A saved result is for reloading into KINSHIP. For spreadsheets or other tools,
write the summary table and the per-frame scores as CSV:

```python
result.to_dataframe().to_csv("contacts_summary.csv", index=False)
result.scores.to_csv("contact_scores.csv", index_label="frame")
```

The score columns are the `interaction_key` values in the summary table. See
[Working with a ContactResult](contacts.md#working-with-a-contactresult).

## Batch jobs on a cluster

Run the contact analysis as a batch job that only analyzes and saves. Do the
rest later, interactively, from the saved file.

The job script, `analyze_contacts.py`:

```python
from kinship import ContactAnalyzer

analyzer = ContactAnalyzer(scoring="sigmoid")
result = analyzer.analyze(
    "protein.prmtop",
    "trajectory.dcd",
    stride=10,
    n_jobs=-1,          # one worker per CPU the job was given
    verbose=True,       # progress goes to the job log
)
result.save("contacts_results.h5")
print(f"Saved {result.n_interactions} contacts over {result.n_frames} frames")
```

A SLURM submission script for it (adjust modules and environment for your
cluster):

```bash
#!/bin/bash
#SBATCH --job-name=kinship_contacts
#SBATCH --output=kinship_%j.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# Make conda available in the batch shell; adjust for your cluster
eval "$(conda shell.bash hook)"
conda activate kinship
python analyze_contacts.py
```

`n_jobs=-1` uses every CPU the node reports, which can be more than the job
was allocated; on shared nodes set `n_jobs` to the value of `--cpus-per-task`.
Each run writes temporary files to a `kinship-…` folder in `scratch_dir`
(default: the current directory); point `scratch_dir` at fast local or scratch
storage on the cluster. See
[Frames, parallel runs, and scratch files](trajectory.md#frames-parallel-runs-and-scratch-files).

Later, load and analyze the result:

```python
from kinship import ContactResult, InteractionType

result = ContactResult.load("contacts_results.h5")

hbonds = result.filter_by_type([InteractionType.HBOND])
stable = result.filter_by_occupancy(min_occupancy=0.8)
print(f"{hbonds.n_interactions} hydrogen bonds, {stable.n_interactions} contacts in ≥80% of frames")

df = result.to_dataframe()
print(df.groupby("interaction_type").size())
```

## Building networks from saved results

Networks accept saved results, so the contact analysis does not run again.

### KIF

`KIFNetwork.from_result` takes a trajectory result and the collective variable,
one value per analyzed frame:

```python
import numpy as np
from kinship import KIFNetwork

cv = np.linspace(0.0, 1.0, result.n_frames)    # replace with your collective variable
kif = KIFNetwork.from_result(result, target_values=cv, name="adk")
print(kif.metadata)
```

When the trajectory was analyzed with `stride`, the collective variable must
use the same frames. Continue with regression or classification as in
[Key interactions (KIF)](kif.md).

### KIN

Add one saved result per structure with `add_result`, then align:

```python
from kinship import KINNetwork

# Earlier, for example in batch jobs
ContactAnalyzer().analyze("protein1.pdb").save("protein1_contacts.json")
ContactAnalyzer().analyze("protein2.pdb").save("protein2_contacts.json")

# Later
kin = KINNetwork("saved")
kin.add_result("protein1", ContactResult.load("protein1_contacts.json"))
kin.add_result("protein2", ContactResult.load("protein2_contacts.json"))
kin.align(chain="A")
print(f"{len(kin.shared_contacts())} shared contacts")
```

`align()` reads each sequence from the result's `source_file`, the structure
path recorded at analysis time. If the structures have moved, or you load the
results on another machine, pass a precomputed alignment with
`align(msa=...)`; see [Shared networks (KIN)](kin.md).
`KINNetwork.from_result(result)` makes a network from a single result.

### WatCon

`WatConNetwork.from_result(result)` gives a network for water-network
summaries. Spatial analyses also need the water coordinates, which are read
from the structure or trajectory. Pass the saved result together with the
files and the same water options used for the analysis; the contacts are not
recomputed:

```python
from kinship import WatConNetwork

water_options = dict(active_region="protein and resid 7-15", water_contacts_only=True)
water_result = ContactAnalyzer(scoring="sigmoid").analyze(
    "protein.prmtop", "trajectory.dcd", include_waters=True, verbose=False, **water_options
)
water_result.save("water_contacts.h5")

network = WatConNetwork("hydration")
network.add_structure(
    "adk",
    contact_result=ContactResult.load("water_contacts.h5"),
    topology="protein.prmtop",
    trajectory="trajectory.dcd",
    **water_options,
)
print(network.summarize_water_network().interaction_counts)
```

See [Water networks (WatCon)](watcon.md).

## Legacy KIN and KIF files

Contact files written by the original KIN and KIF programs load into a
`ContactResult`, so they can be filtered, compared, and saved like any other
result. Example files are in `kin_kif_examples/` in the repository.

| Function | Reads | Result |
|---|---|---|
| `load_kin_pdb(path)` | KIN static-structure file: a header line, then one contact per line, `SER1 ARG5 hbond mc-mc` | Binary, one frame |
| `load_kin_md(path)` | KIN MD file: one line of comma-separated contacts in the same form | Binary, one frame |
| `load_kif(path)` | KIF file: a first line of contacts such as `3Trp 6Arg Hbond`, then one line of comma-separated scores per frame | `scoring_type="continuous"`, one row of scores per frame |
| `load_legacy(path, format=None)` | Any of the above. The format is guessed from the file name and first line, or set with `format="kin_pdb"`, `"kin_md"`, or `"kif"` | As above |

```python
from kinship.contacts import load_kin_pdb, load_kin_md, load_kif, load_legacy

kin_pdb = load_kin_pdb("KIN_PDB_contacts.txt")
kin_md = load_kin_md("KIN_MD_contacts.csv")
kif_result = load_kif("kif_contacts.csv")

print(kin_pdb.n_interactions, kin_pdb.metadata["source_format"])
print(kif_result.n_interactions, kif_result.n_frames, kif_result.scoring_type)

for name in ["KIN_PDB_contacts.txt", "KIN_MD_contacts.csv", "kif_contacts.csv"]:
    print(name, "->", load_legacy(name).metadata["source_format"])
```

What the loaders fill in:

- Every residue is placed in chain `A`, and every contact has distance 0.
- KIN residue parts (`mc`, `sc`, `wc`) are kept. KIF files have none, so parts
  are `unknown`.
- KIF `Other` contacts become `vdw`, and `Saltbr` becomes `saltbridge`.
- For KIF files, a contact's occupancy (`interaction.occupancy`,
  `get_occupancies()`, and the `occupancy` column of `to_dataframe()`) is its
  mean score, which can be above 1, not a fraction of frames.
- `metadata["source_format"]` records the format; `load_kif` also records
  `metadata["n_frames"]`.

The KIF per-frame scores work like those of a KINSHIP trajectory:

```python
scores = kif_result.get_scores_for_contact(res1_name="TRP", res1_num=3, res2_name="ARG", res2_num=6)
print(f"mean {scores.mean():.2f}, max {scores.max():.2f}")

hbonds = kif_result.filter_by_type([InteractionType.HBOND])
print(f"{hbonds.n_interactions} hydrogen bonds")

kif_result.save("kif_converted.h5")    # now a KINSHIP result file
```

A loaded KIF result can go into `KIFNetwork.from_result(kif_result, target_values=cv)`
with a collective variable that has one value per frame of the KIF file.
