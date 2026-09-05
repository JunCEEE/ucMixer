"""
ucMixer -- mixed unit-cell crystal models for diffraction simulation.

A crystal made of two or more chemical species -- an excited and a ground
state, say -- is a lattice of unit-cell sites, each holding one species.  This
package builds that object and nothing else: it reads the unit cells, mixes
them over the lattice, orients the result, and hands out the atoms.  Computing
a diffraction pattern from them is the caller's job.

Modules:

    cell          basis matrices, volumes, and the lattice of cell sites
    unitcell      UnitCell -- one species, read with gemmi, B-factors kept
    distribution  how species are laid out: random, layered, core-shell, clustered
    crystal       Crystal -- the mixed lattice; rotate, redistribute, atoms
    io            export to XYZ, PDB, ASE and HDF5

Typical use:

    from ucMixer import Crystal

    cry = Crystal.from_files(
        [("dark.pdb", 0.7), ("light.pdb", 0.3)],
        n_cells=(20, 20, 20),
        seed=42,
    )
    cry.random_orientation(rng=0)
    cry.redistribute(mode="clustered", n_domains=16, seed=7)

    for name, group in cry.groups().items():
        unit = group["unit_cell"]          # atoms of one unit cell
        shifts = group["site_positions"]   # where to put copies of it

Everything is in Angstrom and degrees.  The core needs only numpy and gemmi;
ase and h5py are optional and only used by the export helpers.
"""

import subprocess
from pathlib import Path

from .cell import (
    b_matrix,
    base_vectors,
    cell_volume,
    d_spacing,
    lattice_sites,
    n_cells_for_box,
    o_matrix,
    reciprocal_cell,
)
from .crystal import Crystal, random_rotation
from .distribution import (
    MODES,
    assign_sites,
    clustered,
    core_shell,
    layered,
    quotas,
    random_split,
)
from .io import crystal_to_ase, save_h5, write_pdb, write_xyz
from .unitcell import UnitCell, read_unit_cell

_BASE_VERSION = "0.1.0"


def _get_git_short_sha():
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return sha or None
    except Exception:
        return None


_sha = _get_git_short_sha()
__version__ = f"{_BASE_VERSION}+g{_sha}" if _sha else _BASE_VERSION

__all__ = [
    "__version__",
    # crystal
    "Crystal",
    "random_rotation",
    # unitcell
    "UnitCell",
    "read_unit_cell",
    # distribution
    "MODES",
    "assign_sites",
    "clustered",
    "core_shell",
    "layered",
    "quotas",
    "random_split",
    # cell
    "base_vectors",
    "b_matrix",
    "cell_volume",
    "d_spacing",
    "lattice_sites",
    "n_cells_for_box",
    "o_matrix",
    "reciprocal_cell",
    # io
    "crystal_to_ase",
    "save_h5",
    "write_pdb",
    "write_xyz",
]
