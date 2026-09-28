import numpy as np
import pytest

from ucMixer.cell import base_vectors
from ucMixer.unitcell import UnitCell, read_unit_cell

B_FACTORS = [11.50, 22.25, 33.75, 44.00]
OCCUPANCIES = [1.00, 0.80, 1.00, 1.00]


def test_reading_keeps_b_factors_and_occupancies(pdb_p1):
    unit = read_unit_cell(pdb_p1)
    np.testing.assert_allclose(unit.b_factors, B_FACTORS)
    np.testing.assert_allclose(unit.occupancies, OCCUPANCIES, atol=1e-6)
    np.testing.assert_array_equal(unit.atomic_numbers, [7, 6, 6, 8])
    assert list(unit.elements) == ["N", "C", "C", "O"]


def test_cell_and_spacegroup_come_from_cryst1(pdb_p212121):
    unit = read_unit_cell(pdb_p212121)
    np.testing.assert_allclose(unit.cell, (20.0, 30.0, 40.0, 90.0, 90.0, 90.0))
    assert unit.spacegroup == "P 21 21 21"
    assert unit.name == "p212121"


def test_symmetry_expansion_multiplies_the_atom_count(pdb_p212121):
    asu = read_unit_cell(pdb_p212121, expand_symmetry=False)
    full = read_unit_cell(pdb_p212121, expand_symmetry=True)
    assert asu.n_atoms == 4
    assert full.n_operations == 4
    assert full.n_atoms == 4 * asu.n_atoms
    assert full.expanded and not asu.expanded


def test_every_symmetry_copy_carries_its_parent_b_factor(pdb_p212121):
    full = read_unit_cell(pdb_p212121)
    np.testing.assert_allclose(full.b_factors, B_FACTORS * 4)
    np.testing.assert_allclose(full.occupancies, OCCUPANCIES * 4, atol=1e-6)
    # the identity operator is first, so the original atoms come through unmoved
    np.testing.assert_allclose(full.positions[:4], read_unit_cell(
        pdb_p212121, expand_symmetry=False).positions)


def test_p1_expansion_is_a_no_op(pdb_p1):
    asu = read_unit_cell(pdb_p1, expand_symmetry=False)
    full = read_unit_cell(pdb_p1, expand_symmetry=True)
    assert full.n_operations == 1
    np.testing.assert_allclose(full.positions, asu.positions, atol=1e-10)


def test_expanding_twice_warns_and_changes_nothing(pdb_p212121):
    full = read_unit_cell(pdb_p212121)
    with pytest.warns(RuntimeWarning, match="already symmetry-expanded"):
        again = full.expand_symmetry()
    assert again.n_atoms == full.n_atoms


def test_missing_cell_raises_a_clear_error(pdb_no_cell):
    with pytest.raises(ValueError, match="CRYST1"):
        read_unit_cell(pdb_no_cell)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_unit_cell(tmp_path / "nope.pdb")


def test_positions_use_the_same_frame_as_base_vectors(pdb_triclinic):
    unit = read_unit_cell(pdb_triclinic)
    # fractional -> Cartesian round trip through our own basis
    frac = unit.fractional_positions
    np.testing.assert_allclose(frac @ base_vectors(unit.cell), unit.positions, atol=1e-9)
    # and the first atom is where the PDB put it
    np.testing.assert_allclose(unit.positions[0], [1.0, 2.0, 3.0], atol=1e-6)


def test_wrap_molecule_brings_the_group_into_the_cell(pdb_p212121):
    wrapped = read_unit_cell(pdb_p212121, wrap="molecule")
    frac = wrapped.fractional_positions
    # every symmetry copy's centroid is inside the cell
    centroids = frac.reshape(4, 4, 3).mean(axis=1)
    assert np.all(centroids >= 0.0) and np.all(centroids < 1.0)


def test_wrap_molecule_is_the_default(pdb_p212121):
    default = read_unit_cell(pdb_p212121)
    explicit = read_unit_cell(pdb_p212121, wrap="molecule")
    np.testing.assert_allclose(default.positions, explicit.positions)
    # wrap=None opts out: gemmi's raw output puts some copies outside the cell
    raw = read_unit_cell(pdb_p212121, wrap=None)
    centroids = raw.fractional_positions.reshape(4, 4, 3).mean(axis=1)
    assert np.any(centroids < 0.0) or np.any(centroids >= 1.0)


def test_wrap_rejects_unknown_mode(pdb_p1):
    with pytest.raises(ValueError, match="wrap must be"):
        read_unit_cell(pdb_p1, wrap="everything")


def test_debye_waller_matches_the_formula(pdb_p1):
    unit = read_unit_cell(pdb_p1)
    q = np.array([0.0, 0.5, 1.0, 2.0])
    dw = unit.debye_waller(q)
    assert dw.shape == (unit.n_atoms, q.size)
    expected = np.exp(-unit.b_factors[:, None] * q[None, :] ** 2 / (16 * np.pi**2))
    np.testing.assert_allclose(dw, expected)
    np.testing.assert_allclose(dw[:, 0], 1.0)


def test_debye_waller_collapses_when_all_b_are_equal(pdb_p1):
    unit = read_unit_cell(pdb_p1).set_b_factors(20.0)
    q = np.array([0.0, 1.0])
    dw = unit.debye_waller(q)
    assert dw.shape == (2,)
    np.testing.assert_allclose(dw, np.exp(-20.0 * q**2 / (16 * np.pi**2)))


def test_b_factor_mutators(pdb_p1):
    unit = read_unit_cell(pdb_p1)
    original = unit.b_factors.copy()
    unit.scale_b_factors(2.0)
    np.testing.assert_allclose(unit.b_factors, 2.0 * original)
    unit.set_b_factors(5.0)
    np.testing.assert_allclose(unit.b_factors, 5.0)


def test_centre_of_mass_is_z_weighted(pdb_p1):
    unit = read_unit_cell(pdb_p1)
    z = unit.atomic_numbers.astype(float)
    np.testing.assert_allclose(
        unit.centre_of_mass(), (z[:, None] * unit.positions).sum(0) / z.sum()
    )
    np.testing.assert_allclose(
        unit.centre_of_mass(weight=None), unit.positions.mean(axis=0)
    )


def test_repeat_builds_a_supercell(pdb_p1):
    unit = read_unit_cell(pdb_p1)
    big = unit.repeat((2, 1, 3))
    assert big.n_atoms == 6 * unit.n_atoms
    assert big.cell[:3] == (40.0, 30.0, 120.0)
    np.testing.assert_allclose(big.b_factors, np.tile(unit.b_factors, 6))


def test_copy_is_independent(pdb_p1):
    unit = read_unit_cell(pdb_p1)
    clone = unit.copy()
    clone.set_b_factors(99.0)
    assert unit.b_factors.max() < 99.0


def test_repr_mentions_the_essentials(pdb_p212121):
    text = repr(read_unit_cell(pdb_p212121))
    assert "p212121" in text and "n_atoms=16" in text and "P 21 21 21" in text


def test_construction_validates_the_cell():
    with pytest.raises(ValueError, match="alpha"):
        UnitCell(
            positions=np.zeros((1, 3)),
            atomic_numbers=[6],
            elements=["C"],
            b_factors=[1.0],
            occupancies=[1.0],
            cell=(1.0, 2.0, 3.0),
        )
