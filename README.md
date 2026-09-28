# ucMixer

[![tests](https://github.com/JunCEEE/ucMixer/actions/workflows/test.yml/badge.svg)](https://github.com/JunCEEE/ucMixer/actions/workflows/test.yml)

Mixed unit-cell crystal models for diffraction simulation.

A crystal made of two or more species — an excited and a ground state, say —
is a lattice of unit-cell sites, each holding one species. `ucMixer` builds
that object and nothing else: it reads the unit cells, mixes them over the
lattice, orients the result, and hands out the atoms. Computing a diffraction
pattern from them is the caller's job.

Unit cells are read with **gemmi**, so per-atom **B-factors and occupancies
survive** — including through the spacegroup expansion, where every symmetry
copy inherits the B-factor of the atom it came from.

## Install

```bash
pip install -e /gpfs/exfel/data/scratch/juncheng/tr-SFX/software/ucMixer
```

The core needs only `numpy` and `gemmi`. `ase` and `h5py` are optional and used
only by the export helpers:

```bash
pip install -e '.[export]'
```

There is no dependency on `swads`, `braggsim` or `reborn`.

## Use

```python
from ucMixer import Crystal

cry = Crystal.from_files(
    [("model_dark.pdb", 0.7), ("model_3ps.pdb", 0.3)],
    n_cells=(15, 15, 25),
    seed=12459,
    names=["ground", "excited"],
)

cry.random_orientation(rng=0)              # uniform random orientation
cry.redistribute(mode="clustered", n_domains=16, seed=7)
cry.select_beam_overlap(radius=300.0)      # Angstrom; a beam narrower than the crystal

print(cry)
# Crystal(n_cells=(15, 15, 25), sites=5625, atoms=26511210, size=100.4 x 100.4 x 102.0 nm,
#         mode='clustered', [ground=0.700, excited=0.300], rotated, 2013/5625 selected)
```

A scattering code usually wants the per-species view rather than the whole
expanded crystal — one set of unit-cell atoms plus the translations to apply
to it:

```python
for name, group in cry.groups().items():
    unit = group["unit_cell"]              # UnitCell: positions, B-factors, ...
    shifts = group["site_positions"]       # (n_sites, 3) Angstrom, rotated
    dw = unit.debye_waller(q_mags)         # exp(-B q^2 / 16 pi^2)
```

`cry.atoms()` materialises everything at once (`positions`, `atomic_numbers`,
`elements`, `b_factors`, `occupancies`, `species`) — fine for a small block,
expensive for a big one. `cry.n_atoms` tells you how large it will be.

## Tutorials

The [`tutorials/`](tutorials/) folder holds notebooks for each part of the
package: a quickstart, the distribution modes, orientation and beam overlap,
the inputs a scattering code needs, and export. They run on two small toy
structures that ship with the repo, and CI re-runs them on every push. See
[tutorials/README.md](tutorials/README.md).

## Distribution modes

`Crystal.redistribute(mode=..., seed=..., **kwargs)` re-rolls which species sits
where, leaving the lattice and the orientation alone.

| mode | shape | arguments |
|---|---|---|
| `random` | species interleaved at random | — |
| `layered` | contiguous slabs along a lattice axis | `axis=0/1/2` |
| `core_shell` | species 0 forms a core, the rest are shells | `basis=` for real-space shells |
| `clustered` | compact Voronoi domains, randomly placed | `n_domains=` |

Every mode gives exact per-species counts. The quota rule is the
largest-remainder split the earlier `swads.utils.split_by_ratio` used, so
distributions generated before and after this package agree: 1:3:2 over 100
sites is 17:50:33.

## Units and conventions

Angstrom and degrees throughout. Two helpers report elsewhere and say so in
their names: `size_nm` and `sigma_inv_m` (`2*pi / size`, in m⁻¹ — the
reciprocal-space peak width set by the domain size).

The real-space basis follows the [DIALS
convention](https://dials.github.io/documentation/conventions.html) — **a**
along x, **b** in the xy plane — which is also what gemmi's orthogonalisation
matrix uses, so positions read from a file and lattice shifts computed here
share one frame. Rotations are 3×3 matrices applied as `positions @ R.T`, and
`rotate` composes onto the current orientation rather than replacing it.

`b_matrix` returns the reciprocal basis **without** the 2π factor, so
`O.T @ B == I` and `q / 2*pi = B @ hkl`.

`debye_waller` uses `exp(-B q² / 16π²)` with `q = 4π sinθ/λ` in Å⁻¹. Beware the
other common convention, `exp(-B s²)` with `s = sinθ/λ`; the two differ by
exactly the 16π² written here.

## Relation to the earlier swads code

`ucMixer` replaces the unit-cell half of `swads.sample` — `build_atoms_from_pdb`,
`create_unit_cells`, `add_unit_cell_shifts`, `get_rotated_unit_cells`,
`select_overlaped_atoms`, `make_shifted_crystal`, `b_matrix`,
`get_base_vectors`. It is a separate package and changes nothing in `swads` or
`braggsim`.

Verified equal to the old path on `structures/model_dark_mod.pdb` at
`n_unitcells = (15, 15, 25)`:

- cell parameters, `b_matrix`, `size_nm` and `sigma_inv_m` — identical;
- lattice shifts — the same set of 5625 vectors;
- atoms per unit cell after symmetry expansion — 13170 either way;
- quota split — identical to `split_by_ratio`.

The **atom positions differ by whole-cell translations**. reborn's
`tight_packing=True` and gemmi's raw operator output place each symmetry copy
in a different cell of the lattice; every one of the six symmetry blocks matches
exactly after an integer shift of (0,0,-1), (0,0,0), (-1,0,-1), (-1,-1,0),
(-1,-1,-1), (0,-1,0) cells. The infinite crystal is the same either way, and
only surface molecules of a finite block are affected. `UnitCell.from_file`
therefore defaults to `wrap="molecule"`, which shifts each copy so its centroid
lands inside the cell and gives a definite packing; pass `wrap=None` to keep
gemmi's raw operator placement.

What the old path could not do: it discarded B-factors. `model_dark_mod.pdb`
carries 859 distinct B-factors between 1.00 and 60.62 Å²; they now survive to
`unit.b_factors` and `unit.debye_waller(q)`.

Out of scope on purpose: scattering amplitudes and atomic form factors. Those
live in `reborn`, which is the dependency being cut here.

## Modules

| module | contents |
|---|---|
| `cell` | basis matrices, volumes, d-spacings, the lattice of cell sites |
| `unitcell` | `UnitCell` — one species, read with gemmi, B-factors kept |
| `distribution` | how species are laid out: random, layered, core-shell, clustered |
| `crystal` | `Crystal` — the mixed lattice; rotate, redistribute, atoms |
| `io` | export to XYZ, PDB, ASE and HDF5 |

## Tests

```bash
pytest tests -q
```

121 tests, no external data — the fixtures write their own PDB files.
