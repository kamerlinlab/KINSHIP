# Installation

KINSHIP needs Python 3.10 or newer. MDAnalysis is easiest to install from
conda-forge, so the recommended route is a conda environment with KINSHIP
installed from source.

## Install

```bash
git clone https://github.com/kamerlinlab/KINSHIP.git
cd KINSHIP

conda create -n kinship python=3.10
conda activate kinship
conda install -c conda-forge mdanalysis
conda install -c bioconda muscle

pip install -e .
```

`pip install -e .` installs the remaining dependencies: NumPy, pandas, SciPy,
scikit-learn, NetworkX, Biopython, Matplotlib, and joblib. The editable install
(`-e`) means a `git pull` updates KINSHIP without reinstalling.

## Optional dependencies

| Package | Needed for | Install |
|---|---|---|
| MUSCLE | Aligning three or more structures in a [KIN network](../user-guide/kin.md), `aligner="muscle"`, or loading a FASTA alignment | `conda install -c bioconda muscle` |
| h5py | Saving and loading `.h5` results | `pip install h5py` |
| TensorFlow | [AP-Net ligand energies](../user-guide/ligands.md) | `pip install tensorflow` |
| MDAnalysisTests | Running the trajectory tests | `pip install MDAnalysisTests` |
| PyMOL | Viewing the `.pml` scripts KINSHIP writes | [pymol.org](https://pymol.org) or `conda install -c conda-forge pymol-open-source` |

Two structures are aligned without MUSCLE. KINSHIP looks for MUSCLE as
`muscle_exe=` (if given), then on `PATH`, then next to the running Python, so a
conda environment's MUSCLE is found even when the environment is not activated.

TensorFlow is imported only when `LigandInteractionAnalyzer` runs. The AP-Net
model weights ship with KINSHIP in `AP-Net/models`, next to the `kinship`
package.

## Check the installation

```python
import kinship
from kinship import ContactAnalyzer

print(kinship.__version__)
result = ContactAnalyzer().analyze("complex.pdb")
print(f"{result.n_interactions} contacts")
```

`tests/1XTS_with_H.pdb` in the repository is a small protein with hydrogens
that works as `complex.pdb` here. To run the test suite:

```bash
pip install -e ".[dev]"
pytest
```

## Next steps

- [Quick start](quickstart.md): one example for each analysis.
- [Preparing your system](preparing-inputs.md): what your structures and
  trajectories need before analysis.
