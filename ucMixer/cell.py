"""Unit-cell geometry: basis matrices, volumes, and the lattice of cell sites.

Everything here is plain numpy over the six cell parameters
``(a, b, c, alpha, beta, gamma)`` with lengths in Angstrom and angles in
degrees.  The real-space basis follows the DIALS convention,

    https://dials.github.io/documentation/conventions.html

so **a** lies along x, **b** in the xy plane, and **c** completes the frame.
"""

from typing import Sequence

import numpy as np

__all__ = [
    "base_vectors",
    "o_matrix",
    "b_matrix",
    "cell_volume",
    "reciprocal_cell",
    "d_spacing",
    "lattice_sites",
    "n_cells_for_box",
]


def _as_cell(cell) -> tuple[float, float, float, float, float, float]:
    cell = tuple(float(v) for v in cell)
    if len(cell) != 6:
        raise ValueError(f"cell must be (a, b, c, alpha, beta, gamma), got {cell!r}")
    a, b, c = cell[:3]
    if min(a, b, c) <= 0:
        raise ValueError(f"cell lengths must be positive, got {cell[:3]!r}")
    return cell


def cell_volume(cell: Sequence[float]) -> float:
    """Unit-cell volume in A^3."""
    a, b, c, al, be, ga = _as_cell(cell)
    al, be, ga = np.deg2rad([al, be, ga])
    return float(
        a
        * b
        * c
        * np.sqrt(
            1.0
            - np.cos(al) ** 2
            - np.cos(be) ** 2
            - np.cos(ga) ** 2
            + 2.0 * np.cos(al) * np.cos(be) * np.cos(ga)
        )
    )


def base_vectors(cell: Sequence[float]) -> np.ndarray:
    """Real-space lattice vectors as the rows of a (3, 3) array, in Angstrom.

    Row 0 is **a**, row 1 is **b**, row 2 is **c**.  Giacovazzo, C. (1992),
    *Fundamentals of Crystallography* (2nd ed., p. 68).
    """
    a, b, c, al, be, ga = _as_cell(cell)
    al, be, ga = np.deg2rad([al, be, ga])
    cos_alpha_star = (np.cos(be) * np.cos(ga) - np.cos(al)) / (np.sin(be) * np.sin(ga))
    sin_alpha_star = np.sqrt(max(0.0, 1.0 - cos_alpha_star**2))
    v_a = np.array([a, 0.0, 0.0])
    v_b = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    v_c = np.array(
        [
            c * np.cos(be),
            -c * np.sin(be) * cos_alpha_star,
            c * np.sin(be) * sin_alpha_star,
        ]
    )
    return np.array([v_a, v_b, v_c])


def o_matrix(cell: Sequence[float]) -> np.ndarray:
    """Orthogonalization matrix ``O = [a b c]`` (columns), in Angstrom.

    ``O`` maps fractional coordinates to Cartesian: ``r = O @ x``.  It is the
    transpose of :func:`base_vectors`.
    """
    return base_vectors(cell).T


def b_matrix(cell: Sequence[float]) -> np.ndarray:
    """Reciprocal-space basis ``B = [a* b* c*]`` (columns), in A^-1.

    Reciprocal vectors are defined without the 2*pi factor, so ``O.T @ B`` is
    the identity and ``q / (2*pi) = B @ hkl``.
    """
    a, b, c, al, be, ga = _as_cell(cell)
    al, be, ga = np.deg2rad([al, be, ga])
    v = cell_volume(cell)

    # fmt: off
    B11 = 1.0 / a                                                       # a*_x
    B12 = 0.0                                                           # b*_x
    B13 = 0.0                                                           # c*_x
    B21 = -np.cos(ga) / (a * np.sin(ga))                                # a*_y
    B22 = 1.0 / (b * np.sin(ga))                                        # b*_y
    B23 = 0.0                                                           # c*_y
    B31 = b * c / v * (
        np.cos(ga) * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        - np.cos(be) * np.sin(ga)
    )                                                                   # a*_z
    B32 = -a * c / v * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)  # b*_z
    B33 = a * b * np.sin(ga) / v                                        # c*_z
    # fmt: on
    return np.array([[B11, B12, B13], [B21, B22, B23], [B31, B32, B33]])


def reciprocal_cell(cell: Sequence[float]) -> tuple[float, ...]:
    """Reciprocal cell parameters ``(a*, b*, c*, alpha*, beta*, gamma*)``.

    Lengths in A^-1 (no 2*pi), angles in degrees.
    """
    b_mat = b_matrix(cell)
    a_star, b_star, c_star = b_mat.T  # columns are the reciprocal vectors
    lengths = [float(np.linalg.norm(v)) for v in (a_star, b_star, c_star)]

    def angle(u, w):
        cos = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
        return float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))

    return (
        *lengths,
        angle(b_star, c_star),
        angle(a_star, c_star),
        angle(a_star, b_star),
    )


def d_spacing(cell: Sequence[float], hkl):
    """d-spacing in Angstrom: a float for one ``(h, k, l)``, ``(N,)`` for an array."""
    hkl = np.atleast_2d(np.asarray(hkl, dtype=float))
    q_over_2pi = hkl @ b_matrix(cell).T  # (N, 3) in A^-1
    mags = np.linalg.norm(q_over_2pi, axis=1)
    with np.errstate(divide="ignore"):
        d = np.where(mags > 0, 1.0 / np.where(mags > 0, mags, 1.0), np.inf)
    return d if d.size > 1 else float(d[0])


def lattice_sites(n_cells: Sequence[int]) -> np.ndarray:
    """Integer lattice indices ``(N, 3)`` for an ``(na, nb, nc)`` block of cells.

    Ordering is ``meshgrid(..., indexing="ij")``: the first index varies
    slowest.  ``N = na * nb * nc``.
    """
    n = np.asarray(n_cells, dtype=int)
    if n.shape != (3,):
        raise ValueError(f"n_cells must have three entries, got {n_cells!r}")
    if np.any(n < 1):
        raise ValueError(f"n_cells must all be >= 1, got {n_cells!r}")
    ii, jj, kk = np.meshgrid(
        np.arange(n[0]), np.arange(n[1]), np.arange(n[2]), indexing="ij"
    )
    return np.column_stack((ii.ravel(), jj.ravel(), kk.ravel()))


def n_cells_for_box(cell: Sequence[float], box_size_A) -> np.ndarray:
    """How many cells fit in a box, as ``ceil(box / cell_lengths) - 1``.

    ``box_size_A`` is a scalar or a 3-vector in Angstrom.  The projection uses
    ``[1, 1, 1] @ base_vectors``, matching the convention this package inherits
    from the earlier ``swads`` code, so it is the sum of the basis vector
    components along each Cartesian axis rather than the individual cell edge
    lengths.
    """
    lengths = np.array([1.0, 1.0, 1.0]) @ base_vectors(cell)
    n = np.ceil(np.asarray(box_size_A, dtype=float) / lengths).astype(int) - 1
    return np.maximum(n, 1)
