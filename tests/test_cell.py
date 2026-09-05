import numpy as np
import pytest

from ucMixer.cell import (
    b_matrix,
    base_vectors,
    cell_volume,
    d_spacing,
    lattice_sites,
    n_cells_for_box,
    o_matrix,
    reciprocal_cell,
)

CELLS = [
    (10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
    (79.1, 79.1, 38.0, 90.0, 90.0, 90.0),
    (3.0, 4.0, 5.0, 60.0, 70.0, 120.0),
    (10.0, 12.0, 14.0, 88.0, 95.0, 101.0),
]


def test_base_vectors_of_a_cubic_cell_are_the_cartesian_axes():
    np.testing.assert_allclose(
        base_vectors((7.0, 7.0, 7.0, 90.0, 90.0, 90.0)), 7.0 * np.eye(3), atol=1e-12
    )


@pytest.mark.parametrize("cell", CELLS)
def test_base_vectors_reproduce_the_cell_parameters(cell):
    a_vec, b_vec, c_vec = base_vectors(cell)
    lengths = [np.linalg.norm(v) for v in (a_vec, b_vec, c_vec)]
    np.testing.assert_allclose(lengths, cell[:3], rtol=1e-12)

    def angle(u, v):
        return np.rad2deg(
            np.arccos(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        )

    np.testing.assert_allclose(
        [angle(b_vec, c_vec), angle(a_vec, c_vec), angle(a_vec, b_vec)],
        cell[3:],
        rtol=1e-10,
    )


@pytest.mark.parametrize("cell", CELLS)
def test_o_matrix_is_the_transpose_of_base_vectors(cell):
    np.testing.assert_allclose(o_matrix(cell), base_vectors(cell).T)


@pytest.mark.parametrize("cell", CELLS)
def test_reciprocal_basis_is_dual_to_the_real_basis(cell):
    np.testing.assert_allclose(o_matrix(cell).T @ b_matrix(cell), np.eye(3), atol=1e-12)


@pytest.mark.parametrize("cell", CELLS)
def test_volume_matches_the_basis_determinant(cell):
    np.testing.assert_allclose(
        cell_volume(cell), abs(np.linalg.det(base_vectors(cell))), rtol=1e-12
    )


def test_reciprocal_cell_of_a_cubic_cell_is_cubic():
    a_star, b_star, c_star, al, be, ga = reciprocal_cell((5.0, 5.0, 5.0, 90, 90, 90))
    np.testing.assert_allclose([a_star, b_star, c_star], 0.2, rtol=1e-12)
    np.testing.assert_allclose([al, be, ga], 90.0, atol=1e-10)


def test_d_spacing_of_a_cubic_cell():
    cell = (10.0, 10.0, 10.0, 90.0, 90.0, 90.0)
    assert d_spacing(cell, (1, 0, 0)) == pytest.approx(10.0)
    assert d_spacing(cell, (2, 0, 0)) == pytest.approx(5.0)
    np.testing.assert_allclose(
        d_spacing(cell, [(1, 0, 0), (1, 1, 0)]), [10.0, 10.0 / np.sqrt(2)]
    )


def test_lattice_sites_shape_and_ordering():
    sites = lattice_sites((2, 3, 4))
    assert sites.shape == (24, 3)
    # meshgrid(indexing="ij"): the first index varies slowest
    np.testing.assert_array_equal(sites[0], [0, 0, 0])
    np.testing.assert_array_equal(sites[1], [0, 0, 1])
    np.testing.assert_array_equal(sites[4], [0, 1, 0])
    np.testing.assert_array_equal(sites[12], [1, 0, 0])
    assert len(np.unique(sites, axis=0)) == 24


def test_lattice_sites_rejects_bad_input():
    with pytest.raises(ValueError):
        lattice_sites((2, 2))
    with pytest.raises(ValueError):
        lattice_sites((2, 0, 2))


def test_n_cells_for_box_of_a_cubic_cell():
    # 100 A box, 10 A cell -> ceil(100/10) - 1 = 9 cells per axis
    np.testing.assert_array_equal(
        n_cells_for_box((10.0, 10.0, 10.0, 90, 90, 90), 100.0), [9, 9, 9]
    )


def test_cell_validation():
    with pytest.raises(ValueError):
        cell_volume((1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        base_vectors((0.0, 2.0, 3.0, 90, 90, 90))
