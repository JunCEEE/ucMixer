"""One crystallographic unit cell, read with gemmi.

The point of going through gemmi rather than a coordinate-only reader is that
the per-atom B-factor and occupancy survive the trip, including through the
spacegroup expansion: every symmetry copy carries the B-factor and occupancy of
the atom it came from.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from .cell import b_matrix, base_vectors, cell_volume, o_matrix

__all__ = ["UnitCell", "read_unit_cell"]

_FOUR_PI_SQ_TIMES_FOUR = 16.0 * np.pi**2


@dataclass
class UnitCell:
    """Atoms of a single unit cell, in Cartesian Angstrom.

    Attributes
    ----------
    positions : (N, 3) float
        Cartesian coordinates in Angstrom, in the frame of
        :func:`ucMixer.cell.base_vectors` (a along x, b in the xy plane).
    atomic_numbers : (N,) int
    elements : (N,) str
    b_factors : (N,) float
        Isotropic B in Angstrom^2.
    occupancies : (N,) float
    cell : tuple
        ``(a, b, c, alpha, beta, gamma)``, Angstrom and degrees.
    spacegroup : str
        Hermann-Mauguin symbol of the source file, or ``"P 1"``.
    name : str
        Short label, by default the file stem.
    expanded : bool
        Whether spacegroup symmetry has been applied.
    n_operations : int
        Number of symmetry operators applied (1 when not expanded).
    """

    positions: np.ndarray
    atomic_numbers: np.ndarray
    elements: np.ndarray
    b_factors: np.ndarray
    occupancies: np.ndarray
    cell: tuple
    spacegroup: str = "P 1"
    name: str = "unit_cell"
    expanded: bool = False
    n_operations: int = 1

    def __post_init__(self):
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        n = self.positions.shape[0]
        self.atomic_numbers = np.asarray(self.atomic_numbers, dtype=int).reshape(n)
        self.elements = np.asarray(self.elements, dtype="<U2").reshape(n)
        self.b_factors = np.asarray(self.b_factors, dtype=float).reshape(n)
        self.occupancies = np.asarray(self.occupancies, dtype=float).reshape(n)
        self.cell = tuple(float(v) for v in self.cell)
        if len(self.cell) != 6:
            raise ValueError("cell must be (a, b, c, alpha, beta, gamma)")

    # ------------------------------------------------------------------ read

    @classmethod
    def from_file(
        cls,
        path,
        expand_symmetry: bool = True,
        remove_hydrogens: bool = False,
        altloc: str | None = "first",
        wrap: str | None = "molecule",
        name: str | None = None,
    ) -> "UnitCell":
        """Read a PDB or mmCIF file into a :class:`UnitCell`.

        Parameters
        ----------
        path : str or Path
            Anything gemmi can read: ``.pdb``, ``.cif``/``.mmcif``, gzipped.
        expand_symmetry : bool
            Apply the spacegroup operators so the result is a full unit cell.
            The file is assumed to hold the asymmetric unit, which is the usual
            case for a PDB entry.
        remove_hydrogens : bool
            Drop hydrogens before expanding.
        altloc : {"first", None}
            ``"first"`` keeps only the first alternative conformation of each
            atom, which is what a single-conformer simulation wants.  ``None``
            keeps every altloc, and their occupancies then sum to about one.
        wrap : {"molecule", "atom", None}
            ``"molecule"`` (the default) shifts each symmetry copy by an
            integer number of cells so its centroid lands inside the cell,
            keeping molecules whole -- the equivalent of reborn's
            ``tight_packing``.  ``"atom"`` wraps every atom independently,
            which splits molecules across the cell boundary.  ``None`` leaves
            the operator output alone.
        name : str, optional
            Label for the species; defaults to the file stem.

        Raises
        ------
        ValueError
            If the file has no unit cell (a missing or degenerate ``CRYST1``),
            or contains no atoms.
        """
        import gemmi

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No such structure file: {path}")

        st = gemmi.read_structure(str(path))
        st.setup_entities()
        if altloc == "first":
            st.remove_alternative_conformations()
        elif altloc is not None:
            raise ValueError(f"altloc must be 'first' or None, got {altloc!r}")
        if remove_hydrogens:
            st.remove_hydrogens()

        cell = st.cell
        if not cell.is_crystal() or cell.volume <= 0:
            raise ValueError(
                f"{path} has no usable unit cell. A CRYST1 record with the cell "
                "parameters and spacegroup is required; see "
                "https://www.wwpdb.org/documentation/file-format-content/format33/sect8.html"
            )
        cell_params = tuple(float(v) for v in cell.parameters)

        sg_symbol = st.spacegroup_hm or "P 1"
        if not st.spacegroup_hm:
            warnings.warn(
                f"{path} declares no spacegroup; assuming P 1 (no symmetry expansion).",
                RuntimeWarning,
                stacklevel=2,
            )

        if len(st) == 0:
            raise ValueError(f"{path} contains no models.")
        if len(st) > 1:
            warnings.warn(
                f"{path} has {len(st)} models; using the first.",
                RuntimeWarning,
                stacklevel=2,
            )

        positions, numbers, elements, b_iso, occ = _collect_atoms(st[0])
        if positions.shape[0] == 0:
            raise ValueError(f"{path} contains no atoms.")

        unit = cls(
            positions=positions,
            atomic_numbers=numbers,
            elements=elements,
            b_factors=b_iso,
            occupancies=occ,
            cell=cell_params,
            spacegroup=sg_symbol,
            name=name if name is not None else path.stem,
        )
        if expand_symmetry:
            unit = unit.expand_symmetry(wrap=wrap)
        elif wrap is not None:
            unit = replace(unit, positions=_wrap(unit, unit.positions, wrap))
        return unit

    # ------------------------------------------------------------- symmetry

    def expand_symmetry(self, wrap: str | None = "molecule") -> "UnitCell":
        """Return a copy with all spacegroup operators applied.

        Every symmetry image repeats the parent atom's element, B-factor and
        occupancy, so a mixed-B structure stays mixed after expansion.
        ``wrap`` is as in :meth:`from_file`.
        """
        import gemmi

        if self.expanded:
            warnings.warn(
                f"{self.name} is already symmetry-expanded; returning it unchanged.",
                RuntimeWarning,
                stacklevel=2,
            )
            return self.copy()

        ops = list(gemmi.SpaceGroup(self.spacegroup).operations())
        n_ops = len(ops)
        frac = self.fractional_positions  # (N, 3)
        images = np.empty((n_ops, frac.shape[0], 3), dtype=float)
        for i, op in enumerate(ops):
            rot = np.array(op.rot, dtype=float) / op.DEN
            tran = np.array(op.tran, dtype=float) / op.DEN
            images[i] = frac @ rot.T + tran

        cartesian = images.reshape(-1, 3) @ base_vectors(self.cell)
        out = replace(
            self,
            positions=cartesian,
            atomic_numbers=np.tile(self.atomic_numbers, n_ops),
            elements=np.tile(self.elements, n_ops),
            b_factors=np.tile(self.b_factors, n_ops),
            occupancies=np.tile(self.occupancies, n_ops),
            expanded=True,
            n_operations=n_ops,
        )
        if wrap is not None:
            n_atoms = frac.shape[0]
            out.positions = _wrap(out, out.positions, wrap, group_size=n_atoms)
        return out

    # ------------------------------------------------------------- geometry

    @property
    def n_atoms(self) -> int:
        return self.positions.shape[0]

    @property
    def base_vectors(self) -> np.ndarray:
        """Lattice vectors as rows, Angstrom."""
        return base_vectors(self.cell)

    @property
    def o_matrix(self) -> np.ndarray:
        return o_matrix(self.cell)

    @property
    def b_matrix(self) -> np.ndarray:
        return b_matrix(self.cell)

    @property
    def volume(self) -> float:
        return cell_volume(self.cell)

    @property
    def fractional_positions(self) -> np.ndarray:
        """Positions in fractional coordinates."""
        return self.positions @ np.linalg.inv(base_vectors(self.cell))

    def centre_of_mass(self, weight: str = "Z") -> np.ndarray:
        """Cartesian centroid in Angstrom, weighted by ``Z`` or unweighted."""
        if weight == "Z":
            w = self.atomic_numbers.astype(float)
        elif weight is None:
            w = np.ones(self.n_atoms)
        else:
            raise ValueError(f"weight must be 'Z' or None, got {weight!r}")
        return (w[:, None] * self.positions).sum(axis=0) / w.sum()

    def repeat(self, n_cells: Sequence[int]) -> "UnitCell":
        """Return a supercell of ``(na, nb, nc)`` cells as a single UnitCell."""
        from .cell import lattice_sites

        sites = lattice_sites(n_cells)
        shifts = sites @ base_vectors(self.cell)  # (n_sites, 3)
        positions = (self.positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        n = len(sites)
        a, b, c, al, be, ga = self.cell
        na, nb, nc = (int(v) for v in n_cells)
        return replace(
            self,
            positions=positions,
            atomic_numbers=np.tile(self.atomic_numbers, n),
            elements=np.tile(self.elements, n),
            b_factors=np.tile(self.b_factors, n),
            occupancies=np.tile(self.occupancies, n),
            cell=(a * na, b * nb, c * nc, al, be, ga),
        )

    # ------------------------------------------------------------ B-factors

    def set_b_factors(self, value) -> "UnitCell":
        """Set every B-factor (scalar, or an array of length ``n_atoms``)."""
        self.b_factors = np.broadcast_to(
            np.asarray(value, dtype=float), (self.n_atoms,)
        ).copy()
        return self

    def scale_b_factors(self, factor: float) -> "UnitCell":
        """Multiply every B-factor by ``factor``."""
        self.b_factors = self.b_factors * float(factor)
        return self

    def debye_waller(self, q_mags) -> np.ndarray:
        """Isotropic Debye-Waller factors ``exp(-B q^2 / (16 pi^2))``.

        ``q_mags`` are in Angstrom^-1 in the ``q = 4 pi sin(theta) / lambda``
        convention, i.e. including the 2*pi.  Beware the other common
        convention, ``exp(-B s^2)`` with ``s = sin(theta)/lambda``; the two
        differ by exactly the 16*pi^2 written here.

        Returns
        -------
        (n_atoms, n_q) array, or (n_q,) if every B-factor is identical.
        """
        q = np.asarray(q_mags, dtype=float)
        b = self.b_factors
        if np.ptp(b) == 0.0:
            return np.exp(-b[0] * q**2 / _FOUR_PI_SQ_TIMES_FOUR)
        return np.exp(
            -b[:, None] * (q.ravel() ** 2)[None, :] / _FOUR_PI_SQ_TIMES_FOUR
        ).reshape(self.n_atoms, *q.shape)

    # ----------------------------------------------------------------- misc

    def copy(self) -> "UnitCell":
        return replace(
            self,
            positions=self.positions.copy(),
            atomic_numbers=self.atomic_numbers.copy(),
            elements=self.elements.copy(),
            b_factors=self.b_factors.copy(),
            occupancies=self.occupancies.copy(),
        )

    def __len__(self) -> int:
        return self.n_atoms

    def __repr__(self) -> str:
        a, b, c, al, be, ga = self.cell
        return (
            f"UnitCell(name={self.name!r}, n_atoms={self.n_atoms}, "
            f"spacegroup={self.spacegroup!r}, expanded={self.expanded}, "
            f"cell=({a:.3f}, {b:.3f}, {c:.3f}, {al:.2f}, {be:.2f}, {ga:.2f}), "
            f"B=[{self.b_factors.min():.2f}, {self.b_factors.max():.2f}])"
        )


def read_unit_cell(path, **kwargs) -> UnitCell:
    """Convenience alias for :meth:`UnitCell.from_file`."""
    return UnitCell.from_file(path, **kwargs)


# --------------------------------------------------------------------- private


def _collect_atoms(model):
    """Pull positions, elements, B-factors and occupancies out of a gemmi model."""
    import gemmi  # noqa: F401  (kept for symmetry with the callers)

    xyz, numbers, elements, b_iso, occ = [], [], [], [], []
    for chain in model:
        for residue in chain:
            for atom in residue:
                xyz.append((atom.pos.x, atom.pos.y, atom.pos.z))
                numbers.append(atom.element.atomic_number)
                elements.append(atom.element.name)
                b_iso.append(atom.b_iso)
                occ.append(atom.occ)
    return (
        np.asarray(xyz, dtype=float).reshape(-1, 3),
        np.asarray(numbers, dtype=int),
        np.asarray(elements, dtype="<U2"),
        np.asarray(b_iso, dtype=float),
        np.asarray(occ, dtype=float),
    )


def _wrap(unit: UnitCell, positions: np.ndarray, mode: str, group_size: int | None = None):
    """Wrap Cartesian positions into the unit cell.

    ``mode="atom"`` wraps each atom; ``mode="molecule"`` wraps each group of
    ``group_size`` consecutive atoms as a rigid body, by the integer shift that
    brings the group centroid inside the cell.
    """
    basis = base_vectors(unit.cell)
    inv = np.linalg.inv(basis)
    frac = positions @ inv
    if mode == "atom":
        frac = frac - np.floor(frac)
    elif mode == "molecule":
        if not group_size:
            group_size = frac.shape[0]
        groups = frac.reshape(-1, group_size, 3)
        centroids = groups.mean(axis=1, keepdims=True)
        groups = groups - np.floor(centroids)
        frac = groups.reshape(-1, 3)
    else:
        raise ValueError(f"wrap must be None, 'atom' or 'molecule', got {mode!r}")
    return frac @ basis
