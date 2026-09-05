"""The Crystal: a block of unit-cell sites, each holding one of several species.

A :class:`Crystal` is a lattice of ``n_cells`` sites plus a label per site
saying which :class:`~ucMixer.unitcell.UnitCell` sits there.  That is all the
state there is: atom positions and the orientation are *derived*, never stored
rotated, so ``rotate`` and ``redistribute`` are both cheap and repeatable.

    from ucMixer import Crystal

    cry = Crystal.from_files(
        [("dark.pdb", 0.7), ("light.pdb", 0.3)],
        n_cells=(20, 20, 20),
        seed=42,
    )
    cry.rotate(some_matrix)
    cry.redistribute(mode="clustered", n_domains=16, seed=7)

Units are Angstrom and degrees throughout.  The two helpers that report in
other units say so in their names: :attr:`size_nm` and :attr:`sigma_inv_m`.
"""

from __future__ import annotations

import warnings
from typing import Iterable, Sequence

import numpy as np

from . import distribution as _dist
from .cell import base_vectors, b_matrix, lattice_sites, n_cells_for_box, o_matrix
from .unitcell import UnitCell

__all__ = ["Crystal", "random_rotation"]


def random_rotation(rng=None) -> np.ndarray:
    """A uniformly distributed 3x3 rotation matrix.

    Shoemake's quaternion sampling, so no scipy dependency.  ``rng`` is a
    seed or a ``numpy.random.Generator``.
    """
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    u1, u2, u3 = rng.random(3)
    s1, s2 = np.sqrt(1.0 - u1), np.sqrt(u1)
    w = s1 * np.sin(2 * np.pi * u2)
    x = s1 * np.cos(2 * np.pi * u2)
    y = s2 * np.sin(2 * np.pi * u3)
    z = s2 * np.cos(2 * np.pi * u3)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Crystal:
    """A finite crystal built from a mixture of unit cells."""

    def __init__(
        self,
        species: Sequence[UnitCell],
        fractions: Sequence[float] | None = None,
        n_cells: Sequence[int] | None = None,
        box_size: float | Sequence[float] | None = None,
        mode: str = "random",
        seed=None,
        cell_atol: float = 1e-6,
        **mode_kwargs,
    ):
        self.species = list(species)
        if not self.species:
            raise ValueError("a Crystal needs at least one species")

        if fractions is None:
            fractions = np.ones(len(self.species))
        fractions = np.asarray(fractions, dtype=float)
        if fractions.size != len(self.species):
            raise ValueError(
                f"got {fractions.size} fractions for {len(self.species)} species"
            )
        self.fractions = fractions

        self.cell = self.species[0].cell
        self._warn_on_mismatched_cells(cell_atol)

        if (n_cells is None) == (box_size is None):
            raise ValueError("give exactly one of n_cells or box_size")
        if box_size is not None:
            n_cells = n_cells_for_box(self.cell, box_size)
        self.n_cells = tuple(int(v) for v in np.asarray(n_cells).reshape(3))

        self.site_ijk = lattice_sites(self.n_cells)
        self.rotation = np.eye(3)
        self.site_mask = np.ones(self.n_sites, dtype=bool)

        self.mode = mode
        self.seed = seed
        self.mode_kwargs = dict(mode_kwargs)
        self.site_labels = _dist.assign_sites(
            self.site_ijk, self.fractions, mode=mode, seed=seed, **mode_kwargs
        )

    # -------------------------------------------------------- construction

    @classmethod
    def from_files(
        cls,
        file_fraction_pairs: Iterable[tuple],
        n_cells: Sequence[int] | None = None,
        box_size=None,
        mode: str = "random",
        seed=None,
        names: Sequence[str] | None = None,
        mode_kwargs: dict | None = None,
        **read_kwargs,
    ) -> "Crystal":
        """Read each species from a structure file and mix them over a lattice.

        Parameters
        ----------
        file_fraction_pairs
            ``[(path, fraction), ...]``.  A bare list of paths is also accepted
            and gives every species an equal share.
        n_cells, box_size
            The lattice extent, as a cell count or as a box in Angstrom.
        mode, seed
            Passed to :func:`ucMixer.distribution.assign_sites`.
        names
            Optional species labels; default is each file's stem.
        mode_kwargs
            Extra arguments for the distribution rule, e.g.
            ``{"n_domains": 16}`` for ``mode="clustered"``.
        **read_kwargs
            Forwarded to :meth:`ucMixer.unitcell.UnitCell.from_file`, e.g.
            ``expand_symmetry=False`` or ``remove_hydrogens=True``.
        """
        pairs = list(file_fraction_pairs)
        if pairs and not isinstance(pairs[0], (tuple, list)):
            pairs = [(p, 1.0) for p in pairs]
        if names is not None and len(names) != len(pairs):
            raise ValueError("names must have one entry per species")

        species = [
            UnitCell.from_file(
                path,
                name=None if names is None else names[i],
                **read_kwargs,
            )
            for i, (path, _) in enumerate(pairs)
        ]
        fractions = [float(f) for _, f in pairs]
        return cls(
            species,
            fractions=fractions,
            n_cells=n_cells,
            box_size=box_size,
            mode=mode,
            seed=seed,
            **(mode_kwargs or {}),
        )

    @classmethod
    def from_unit_cells(cls, species, **kwargs) -> "Crystal":
        """Build from :class:`UnitCell` objects you already have in hand."""
        return cls(species, **kwargs)

    def _warn_on_mismatched_cells(self, atol: float) -> None:
        ref = base_vectors(self.cell)
        for unit in self.species[1:]:
            other = base_vectors(unit.cell)
            if not np.allclose(ref, other, atol=atol):
                warnings.warn(
                    "Species have different unit cells; the lattice follows "
                    f"{self.species[0].name!r}:\n{ref}\nvs {unit.name!r}:\n{other}",
                    UserWarning,
                    stacklevel=3,
                )

    # -------------------------------------------------------- distribution

    def redistribute(self, mode: str | None = None, seed=None, **kwargs) -> "Crystal":
        """Re-assign species to sites in place; returns ``self`` so it chains.

        ``mode`` defaults to the one used at construction.  Modes are
        ``"random"``, ``"layered"`` (``axis=``), ``"core_shell"`` and
        ``"clustered"`` (``n_domains=``); see :mod:`ucMixer.distribution`.
        """
        mode = self.mode if mode is None else mode
        kwargs = kwargs or (self.mode_kwargs if mode == self.mode else {})
        self.site_labels = _dist.assign_sites(
            self.site_ijk, self.fractions, mode=mode, seed=seed, **kwargs
        )
        self.mode, self.seed, self.mode_kwargs = mode, seed, dict(kwargs)
        return self

    def sites_of(self, species) -> np.ndarray:
        """Boolean mask of the sites holding one species (index or name)."""
        return self.site_labels == self._species_index(species)

    @property
    def realised_fractions(self) -> np.ndarray:
        """The fractions actually achieved, after integer rounding."""
        counts = np.bincount(self.site_labels, minlength=self.n_species)
        return counts / counts.sum()

    # --------------------------------------------------------- orientation

    def rotate(self, matrix) -> "Crystal":
        """Compose a 3x3 rotation onto the current orientation; returns self."""
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError(f"rotation must be 3x3, got {matrix.shape}")
        if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-8):
            raise ValueError("rotation matrix is not orthogonal")
        self.rotation = matrix @ self.rotation
        return self

    def random_orientation(self, rng=None) -> "Crystal":
        """Replace the orientation with a uniformly random one; returns self."""
        self.rotation = random_rotation(rng)
        return self

    def reset_orientation(self) -> "Crystal":
        self.rotation = np.eye(3)
        return self

    @property
    def orientation(self) -> np.ndarray:
        """The accumulated 3x3 rotation, applied as ``positions @ R.T``."""
        return self.rotation

    # ------------------------------------------------------------ geometry

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def species_names(self) -> list[str]:
        return [u.name for u in self.species]

    @property
    def n_sites(self) -> int:
        """Number of unit-cell sites in the lattice, ignoring any selection."""
        return int(np.prod(self.n_cells))

    @property
    def n_selected(self) -> int:
        return int(self.site_mask.sum())

    @property
    def n_atoms(self) -> int:
        """Atoms in the whole crystal, honouring the current selection."""
        per_species = np.array([u.n_atoms for u in self.species])
        counts = np.bincount(
            self.site_labels[self.site_mask], minlength=self.n_species
        )
        return int((per_species * counts).sum())

    @property
    def base_vectors(self) -> np.ndarray:
        """Lattice vectors as rows, rotated, in Angstrom."""
        return base_vectors(self.cell) @ self.rotation.T

    @property
    def o_matrix(self) -> np.ndarray:
        return self.rotation @ o_matrix(self.cell)

    @property
    def b_matrix(self) -> np.ndarray:
        """Reciprocal basis of the rotated crystal, A^-1 (no 2*pi)."""
        return self.rotation @ b_matrix(self.cell)

    @property
    def site_positions(self) -> np.ndarray:
        """Origin of every unit-cell site, ``(n_sites, 3)`` Angstrom, rotated."""
        return self.site_ijk @ self.base_vectors

    @property
    def crystal_cell(self) -> np.ndarray:
        """The block's own lattice vectors as rows: cell vectors x ``n_cells``."""
        return self.base_vectors * np.asarray(self.n_cells, dtype=float)[:, None]

    @property
    def centre(self) -> np.ndarray:
        """Centroid of the (selected) site origins, in Angstrom."""
        return self.site_positions[self.site_mask].mean(axis=0)

    @property
    def size_A(self) -> np.ndarray:
        """Extent along a, b, c in Angstrom: cell lengths x ``n_cells``."""
        lengths = np.linalg.norm(base_vectors(self.cell), axis=1)
        return lengths * np.asarray(self.n_cells, dtype=float)

    @property
    def size_nm(self) -> np.ndarray:
        """Extent along a, b, c in nanometres."""
        return self.size_A * 0.1

    @property
    def sigma_inv_m(self) -> np.ndarray:
        """Reciprocal-space peak width ``2*pi / size``, in m^-1.

        The Bragg peaks of a finite crystal have a width set by the domain
        size; this is the quantity a simulation uses to decide how far from a
        reciprocal-lattice point it still has to sample.
        """
        return (2.0 * np.pi) / (self.size_A * 1.0e-10)

    # -------------------------------------------------------- beam overlap

    def beam_overlap_mask(
        self, radius, direction=(0.0, 0.0, 1.0), centre=None
    ) -> np.ndarray:
        """Which sites fall inside a cylinder of the given radius, in Angstrom.

        The cylinder runs along ``direction`` through ``centre`` (the crystal
        centre by default), modelling a beam narrower than the crystal.
        """
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if norm == 0:
            raise ValueError("direction must be a non-zero vector")
        direction = direction / norm
        positions = self.site_positions
        centre = self.centre if centre is None else np.asarray(centre, dtype=float)
        offset = positions - centre
        along = offset @ direction
        r_perp2 = (offset**2).sum(axis=1) - along**2
        return r_perp2 <= float(radius) ** 2

    def select_beam_overlap(self, radius, direction=(0.0, 0.0, 1.0), centre=None):
        """Keep only the sites inside the beam cylinder; returns ``self``."""
        self.site_mask = self.beam_overlap_mask(radius, direction, centre)
        return self

    def clear_selection(self) -> "Crystal":
        """Select every site again; returns ``self``."""
        self.site_mask = np.ones(self.n_sites, dtype=bool)
        return self

    # ----------------------------------------------------------- B-factors

    def set_b_factors(self, value, species=None) -> "Crystal":
        """Set B-factors on one species, or on all of them; returns ``self``."""
        for unit in self._species_list(species):
            unit.set_b_factors(value)
        return self

    def scale_b_factors(self, factor, species=None) -> "Crystal":
        """Multiply B-factors of one or all species; returns ``self``."""
        for unit in self._species_list(species):
            unit.scale_b_factors(factor)
        return self

    def debye_waller(self, q_mags, species=0) -> np.ndarray:
        """Debye-Waller factors of one species; see :meth:`UnitCell.debye_waller`."""
        return self.species[self._species_index(species)].debye_waller(q_mags)

    # --------------------------------------------------------------- atoms

    def groups(self) -> dict:
        """Per-species view: ``{name: {"unit_cell": ..., "site_positions": ...}}``.

        Only selected sites are listed.  This is the shape a scattering code
        wants: one set of atoms per species, plus the lattice translations to
        apply to it.
        """
        positions = self.site_positions
        out = {}
        for i, unit in enumerate(self.species):
            mask = (self.site_labels == i) & self.site_mask
            out[unit.name] = {
                "unit_cell": unit,
                "site_positions": positions[mask],
                "site_ijk": self.site_ijk[mask],
                "fraction": float(self.fractions[i] / self.fractions.sum()),
                "n_sites": int(mask.sum()),
            }
        return out

    def atoms(self) -> dict:
        """Every atom of the (selected) crystal, expanded.

        Returns a dict of arrays: ``positions`` (N, 3) Angstrom,
        ``atomic_numbers``, ``elements``, ``b_factors``, ``occupancies``, and
        ``species`` (the species index of each atom).

        This materialises the whole crystal.  ``n_atoms`` says how large that
        will be; for a big block, iterate :meth:`groups` instead and keep the
        unit cell and its translations separate.
        """
        rot = self.rotation.T
        positions, numbers, elements, b_factors, occupancies, species = [], [], [], [], [], []
        for i, unit in enumerate(self.species):
            mask = (self.site_labels == i) & self.site_mask
            if not mask.any():
                continue
            shifts = self.site_ijk[mask] @ self.base_vectors  # (n_i, 3)
            atom_xyz = unit.positions @ rot  # rotate the cell contents too
            block = (atom_xyz[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
            n_rep = shifts.shape[0]
            positions.append(block)
            numbers.append(np.tile(unit.atomic_numbers, n_rep))
            elements.append(np.tile(unit.elements, n_rep))
            b_factors.append(np.tile(unit.b_factors, n_rep))
            occupancies.append(np.tile(unit.occupancies, n_rep))
            species.append(np.full(block.shape[0], i, dtype=int))

        if not positions:
            empty = np.zeros((0, 3))
            return {
                "positions": empty,
                "atomic_numbers": np.zeros(0, dtype=int),
                "elements": np.zeros(0, dtype="<U2"),
                "b_factors": np.zeros(0),
                "occupancies": np.zeros(0),
                "species": np.zeros(0, dtype=int),
            }
        return {
            "positions": np.concatenate(positions, axis=0),
            "atomic_numbers": np.concatenate(numbers),
            "elements": np.concatenate(elements),
            "b_factors": np.concatenate(b_factors),
            "occupancies": np.concatenate(occupancies),
            "species": np.concatenate(species),
        }

    # ---------------------------------------------------------------- I/O

    def to_ase(self, **kwargs):
        """Convert to ``ase.Atoms``; needs the ``export`` extra."""
        from .io import crystal_to_ase

        return crystal_to_ase(self, **kwargs)

    def write_xyz(self, path) -> None:
        """Write an XYZ file of the expanded crystal (no extra dependencies)."""
        from .io import write_xyz

        write_xyz(self, path)

    def write_pdb(self, path) -> None:
        """Write a PDB via gemmi, keeping B-factors and occupancies."""
        from .io import write_pdb

        write_pdb(self, path)

    def save_h5(self, path, **attrs) -> None:
        """Save the site distribution to HDF5; needs the ``export`` extra."""
        from .io import save_h5

        save_h5(self, path, **attrs)

    # -------------------------------------------------------------- private

    def _species_index(self, species) -> int:
        if isinstance(species, (int, np.integer)):
            index = int(species)
            if not 0 <= index < self.n_species:
                raise IndexError(f"species index {index} out of range")
            return index
        names = self.species_names
        if species not in names:
            raise KeyError(f"no species named {species!r}; have {names}")
        return names.index(species)

    def _species_list(self, species) -> list[UnitCell]:
        if species is None:
            return self.species
        return [self.species[self._species_index(species)]]

    def copy(self) -> "Crystal":
        """Deep-ish copy: new labels, mask and rotation, shared-then-copied cells."""
        other = Crystal.__new__(Crystal)
        other.species = [u.copy() for u in self.species]
        other.fractions = self.fractions.copy()
        other.cell = self.cell
        other.n_cells = self.n_cells
        other.site_ijk = self.site_ijk.copy()
        other.site_labels = self.site_labels.copy()
        other.site_mask = self.site_mask.copy()
        other.rotation = self.rotation.copy()
        other.mode, other.seed = self.mode, self.seed
        other.mode_kwargs = dict(self.mode_kwargs)
        return other

    def __repr__(self) -> str:
        composition = ", ".join(
            f"{name}={f:.3f}"
            for name, f in zip(self.species_names, self.realised_fractions)
        )
        size = " x ".join(f"{v:.1f}" for v in self.size_nm)
        rotated = "" if np.allclose(self.rotation, np.eye(3)) else ", rotated"
        selected = (
            "" if self.site_mask.all() else f", {self.n_selected}/{self.n_sites} selected"
        )
        return (
            f"Crystal(n_cells={self.n_cells}, sites={self.n_sites}, "
            f"atoms={self.n_atoms}, size={size} nm, mode={self.mode!r}, "
            f"[{composition}]{rotated}{selected})"
        )
