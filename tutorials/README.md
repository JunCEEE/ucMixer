# Tutorials

Jupyter notebooks that walk through `ucMixer`, in reading order. Each one
opens on GitHub with its outputs and plots already rendered. CI re-runs every
notebook on each push, so the code in them works with the current package.

| notebook | covers |
|---|---|
| [1 · Quickstart](01_quickstart.ipynb) | two structure files to a mixed crystal; `groups()` versus `atoms()` |
| [2 · Distribution modes](02_distribution_modes.ipynb) | `random`, `layered`, `core_shell`, `clustered`; exact quotas; reproducible seeds |
| [3 · Orientation and beam](03_orientation_and_beam.ipynb) | rotations, and selecting the sites a narrow beam hits |
| [4 · Scattering inputs](04_scattering_inputs.ipynb) | symmetry expansion and B-factors, cell geometry, Debye–Waller factors, a toy structure-factor sum |
| [5 · Export](05_export.ipynb) | XYZ, PDB, ASE and HDF5 |

## Data

`data/dark.pdb` and `data/light.pdb` are toy structures written for these
notebooks, **not real proteins**. They contain 14 atoms each in a
`P 2₁2₁2₁` cell of 30 × 40 × 50 Å, with distinct B-factors and one partial
occupancy. In `light.pdb` the ligand (`LIG`) is moved by about 1.5 Å and its
B-factors are 30 % higher. Everything else is identical. They are small
enough that every notebook runs in a few seconds.

To use your own models, replace the paths in the `Crystal.from_files(...)`
calls.

## Running them

```bash
pip install -e '.[export,tutorials]'
cd tutorials
jupyter lab
```

Notebook 5 needs the `export` extra (`ase`, `h5py`). The others need only the
core package plus `matplotlib`. Files written by the notebooks go to
`tutorials/_output/`, which git ignores.

To run all of them the way CI does:

```bash
pip install nbmake
pytest --nbmake tutorials/
```

## Adding or changing a notebook

- Fix every seed, so the outputs are the same on each run.
- Refer to data with relative paths (`data/...`). Jupyter and nbmake both run
  a notebook from its own folder.
- Don't print `ucMixer.__version__`: it contains the git hash, so the output
  would change with every commit.
- Commit the notebook **with its outputs**, re-executed from the top:
  `jupyter nbconvert --to notebook --execute --inplace tutorials/NN_name.ipynb`.
- Add it to the table above.
