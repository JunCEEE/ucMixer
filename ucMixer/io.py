"""Export helpers: XYZ, PDB, ASE and HDF5.

Only XYZ and PDB work with the core dependencies.  ``ase`` and ``h5py`` are
imported lazily here so that ``import ucMixer`` needs neither; install them
with ``pip install ucMixer[export]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["write_xyz", "write_pdb", "crystal_to_ase", "save_h5"]


def _require(module: str, extra: str = "export"):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{module} is needed for this export but is not installed. "
            f"Install it with: pip install 'ucMixer[{extra}]'"
        ) from exc


def write_xyz(crystal, path) -> None:
    """Write the expanded crystal as an XYZ file, in Angstrom."""
    data = crystal.atoms()
    positions = data["positions"]
    elements = data["elements"]
    path = Path(path)
    with path.open("w") as handle:
        handle.write(f"{positions.shape[0]}\n")
        handle.write(
            f"ucMixer crystal n_cells={crystal.n_cells} "
            f"species={crystal.species_names}\n"
        )
        for symbol, (x, y, z) in zip(elements, positions):
            handle.write(f"{symbol} {x:.6f} {y:.6f} {z:.6f}\n")


def write_pdb(crystal, path) -> None:
    """Write the expanded crystal as a PDB, keeping B-factors and occupancies.

    Every unit-cell site becomes one residue, so the species a given atom came
    from is recoverable from the chain: chain ``A`` is species 0, ``B`` is
    species 1, and so on.  Only the first 26 species get their own chain.
    """
    import gemmi

    data = crystal.atoms()
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(
        *np.linalg.norm(crystal.crystal_cell, axis=1),
        *_cell_angles(crystal.crystal_cell),
    )
    model = gemmi.Model("1")

    n_per_species = {i: u.n_atoms for i, u in enumerate(crystal.species)}
    chains = {}
    serial = 0
    for species_index in np.unique(data["species"]):
        sel = data["species"] == species_index
        letter = chr(ord("A") + int(species_index) % 26)
        chain = chains.setdefault(letter, gemmi.Chain(letter))
        n_atoms_cell = n_per_species[int(species_index)]
        xyz = data["positions"][sel]
        for site_index in range(xyz.shape[0] // n_atoms_cell):
            residue = gemmi.Residue()
            residue.name = "UNK"
            residue.seqid = gemmi.SeqId(site_index + 1, " ")
            lo = site_index * n_atoms_cell
            for j in range(n_atoms_cell):
                serial += 1
                atom = gemmi.Atom()
                atom.name = str(data["elements"][sel][lo + j])
                atom.element = gemmi.Element(str(data["elements"][sel][lo + j]))
                atom.pos = gemmi.Position(*xyz[lo + j])
                atom.b_iso = float(data["b_factors"][sel][lo + j])
                atom.occ = float(data["occupancies"][sel][lo + j])
                residue.add_atom(atom)
            chain.add_residue(residue)
    for chain in chains.values():
        model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.write_pdb(str(path))


def crystal_to_ase(crystal, wrap_cell: bool = True):
    """Convert to ``ase.Atoms`` with ``bfactor`` and ``occupancy`` arrays set."""
    ase = _require("ase")
    from ase import Atoms

    data = crystal.atoms()
    atoms = Atoms(
        numbers=data["atomic_numbers"],
        positions=data["positions"],
    )
    atoms.set_array("bfactor", data["b_factors"])
    atoms.set_array("occupancy", data["occupancies"])
    atoms.set_array("species", data["species"])
    if wrap_cell:
        atoms.set_cell(crystal.crystal_cell)
        atoms.pbc = True
    return atoms


def save_h5(crystal, path, **attrs) -> None:
    """Save the site distribution and the crystal's metadata to HDF5.

    Layout::

        /n_cells                (3,)   int
        /cell                   (6,)   float, (a, b, c, alpha, beta, gamma)
        /rotation               (3, 3) float
        /site_ijk               (N, 3) int
        /site_labels            (N,)   int
        /site_mask              (N,)   bool
        /site_positions         (N, 3) float, Angstrom, rotated
        /species/<name>/...     fraction, n_sites, n_atoms, b_factors

    Extra keyword arguments are written as root attributes -- somewhere to put
    the seed, the pattern index, or whatever the caller wants to keep.
    """
    h5py = _require("h5py")

    with h5py.File(str(path), "w") as h5:
        for key, value in attrs.items():
            if value is not None:
                h5.attrs[key] = value
        h5.attrs["mode"] = crystal.mode
        if crystal.seed is not None:
            h5.attrs["seed"] = crystal.seed
        h5.create_dataset("n_cells", data=np.asarray(crystal.n_cells, dtype=int))
        h5.create_dataset("cell", data=np.asarray(crystal.cell, dtype=float))
        h5.create_dataset("rotation", data=crystal.rotation)
        h5.create_dataset("site_ijk", data=crystal.site_ijk)
        h5.create_dataset("site_labels", data=crystal.site_labels)
        h5.create_dataset("site_mask", data=crystal.site_mask)
        h5.create_dataset("site_positions", data=crystal.site_positions)
        group = h5.create_group("species")
        for index, unit in enumerate(crystal.species):
            sub = group.create_group(unit.name)
            sub.attrs["index"] = index
            sub.attrs["fraction"] = float(
                crystal.fractions[index] / crystal.fractions.sum()
            )
            sub.attrs["realised_fraction"] = float(crystal.realised_fractions[index])
            sub.attrs["spacegroup"] = unit.spacegroup
            sub.attrs["n_sites"] = int((crystal.site_labels == index).sum())
            sub.attrs["n_atoms_per_cell"] = unit.n_atoms
            sub.create_dataset("b_factors", data=unit.b_factors)
            sub.create_dataset("occupancies", data=unit.occupancies)


def _cell_angles(basis: np.ndarray) -> tuple[float, float, float]:
    """Angles alpha, beta, gamma in degrees for lattice vectors given as rows."""
    a, b, c = basis

    def angle(u, v):
        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        return float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))

    return angle(b, c), angle(a, c), angle(a, b)
