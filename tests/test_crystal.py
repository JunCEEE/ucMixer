import numpy as np
import pytest

from ucMixer import Crystal, UnitCell, random_rotation
from ucMixer.cell import base_vectors


@pytest.fixture
def crystal(pdb_p1):
    return Crystal.from_files(
        [(pdb_p1, 0.7), (pdb_p1, 0.3)],
        n_cells=(4, 5, 6),
        seed=1,
        names=["dark", "light"],
    )


# ------------------------------------------------------------- construction


def test_lattice_size_and_composition(crystal):
    assert crystal.n_sites == 4 * 5 * 6
    assert crystal.n_species == 2
    assert crystal.species_names == ["dark", "light"]
    np.testing.assert_allclose(crystal.realised_fractions, [0.7, 0.3], atol=0.02)


def test_atom_count_is_sites_times_atoms_per_cell(crystal):
    assert crystal.n_atoms == crystal.n_sites * crystal.species[0].n_atoms


def test_bare_path_list_gives_equal_shares(pdb_p1):
    cry = Crystal.from_files([pdb_p1, pdb_p1], n_cells=(2, 2, 2), seed=0,
                             names=["a", "b"])
    np.testing.assert_allclose(cry.realised_fractions, [0.5, 0.5])


def test_box_size_sets_the_cell_count(pdb_p1):
    # cell is 20 x 30 x 40 A; a 200 A box -> ceil(200/L) - 1
    cry = Crystal.from_files([(pdb_p1, 1.0)], box_size=200.0, seed=0)
    assert cry.n_cells == (9, 6, 4)


def test_n_cells_and_box_size_are_mutually_exclusive(pdb_p1):
    unit = UnitCell.from_file(pdb_p1)
    with pytest.raises(ValueError, match="exactly one"):
        Crystal([unit], n_cells=(2, 2, 2), box_size=100.0)
    with pytest.raises(ValueError, match="exactly one"):
        Crystal([unit])


def test_mismatched_species_cells_warn(pdb_p1, pdb_triclinic):
    with pytest.warns(UserWarning, match="different unit cells"):
        Crystal.from_files([(pdb_p1, 0.5), (pdb_triclinic, 0.5)], n_cells=(2, 2, 2))


def test_fraction_count_must_match_species_count(pdb_p1):
    unit = UnitCell.from_file(pdb_p1)
    with pytest.raises(ValueError, match="fractions"):
        Crystal([unit], fractions=[0.5, 0.5], n_cells=(2, 2, 2))


def test_empty_species_list_is_rejected():
    with pytest.raises(ValueError, match="at least one species"):
        Crystal([], n_cells=(2, 2, 2))


# ---------------------------------------------------------------- geometry


def test_unrotated_site_positions_are_the_lattice(crystal):
    np.testing.assert_allclose(
        crystal.site_positions, crystal.site_ijk @ base_vectors(crystal.cell)
    )


def test_size_matches_cell_lengths_times_n_cells(crystal):
    np.testing.assert_allclose(crystal.size_A, [20 * 4, 30 * 5, 40 * 6])
    np.testing.assert_allclose(crystal.size_nm, [8.0, 15.0, 24.0])
    np.testing.assert_allclose(
        crystal.sigma_inv_m, 2 * np.pi / (crystal.size_A * 1e-10)
    )


def test_crystal_cell_spans_the_block(crystal):
    np.testing.assert_allclose(
        np.linalg.norm(crystal.crystal_cell, axis=1), crystal.size_A
    )


def test_reciprocal_basis_is_dual_to_the_rotated_real_basis(crystal):
    crystal.random_orientation(rng=2)
    np.testing.assert_allclose(
        crystal.base_vectors @ crystal.b_matrix, np.eye(3), atol=1e-12
    )


# ------------------------------------------------------------- orientation


def test_random_rotation_is_a_proper_rotation():
    for seed in range(5):
        r = random_rotation(seed)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)


def test_rotation_preserves_distances(crystal):
    before = crystal.site_positions
    d_before = np.linalg.norm(before[1:] - before[0], axis=1)
    crystal.random_orientation(rng=7)
    after = crystal.site_positions
    d_after = np.linalg.norm(after[1:] - after[0], axis=1)
    np.testing.assert_allclose(d_before, d_after, atol=1e-9)


def test_rotations_compose_left_to_right(crystal, pdb_p1):
    a, b = random_rotation(1), random_rotation(2)
    other = crystal.copy().reset_orientation()
    crystal.reset_orientation().rotate(a).rotate(b)
    other.rotate(b @ a)
    np.testing.assert_allclose(crystal.rotation, other.rotation, atol=1e-12)


def test_reset_orientation_returns_to_the_identity(crystal):
    crystal.random_orientation(rng=0).reset_orientation()
    np.testing.assert_allclose(crystal.rotation, np.eye(3))


def test_rotate_rejects_a_non_rotation(crystal):
    with pytest.raises(ValueError, match="orthogonal"):
        crystal.rotate(2.0 * np.eye(3))
    with pytest.raises(ValueError, match="3x3"):
        crystal.rotate(np.eye(4))


def test_atoms_are_rotated_with_the_lattice(crystal):
    before = crystal.atoms()["positions"]
    r = random_rotation(4)
    crystal.rotate(r)
    np.testing.assert_allclose(crystal.atoms()["positions"], before @ r.T, atol=1e-9)


# ------------------------------------------------------------ distribution


def test_redistribute_changes_labels_but_not_positions(crystal):
    positions = crystal.site_positions.copy()
    labels = crystal.site_labels.copy()
    crystal.redistribute(seed=999)
    assert not np.array_equal(labels, crystal.site_labels)
    np.testing.assert_allclose(crystal.site_positions, positions)
    np.testing.assert_allclose(crystal.realised_fractions, [0.7, 0.3], atol=0.02)


def test_redistribute_switches_mode(crystal):
    crystal.redistribute(mode="layered", axis=0)
    assert crystal.mode == "layered"
    low = crystal.site_ijk[crystal.sites_of("dark")][:, 0]
    high = crystal.site_ijk[crystal.sites_of("light")][:, 0]
    assert low.max() <= high.min()


def test_redistribute_is_reproducible(crystal):
    a = crystal.redistribute(seed=5).site_labels.copy()
    b = crystal.redistribute(seed=5).site_labels
    np.testing.assert_array_equal(a, b)


def test_sites_of_accepts_index_or_name(crystal):
    np.testing.assert_array_equal(crystal.sites_of(0), crystal.sites_of("dark"))
    with pytest.raises(KeyError):
        crystal.sites_of("nonexistent")
    with pytest.raises(IndexError):
        crystal.sites_of(5)


# ------------------------------------------------------------ beam overlap


def test_beam_mask_selects_an_analytic_cylinder(pdb_p1):
    cry = Crystal.from_files([(pdb_p1, 1.0)], n_cells=(11, 11, 3), seed=0)
    radius = 45.0  # A; cell is 20 x 30 A in the transverse plane
    mask = cry.beam_overlap_mask(radius, direction=(0, 0, 1))
    offset = cry.site_positions - cry.centre
    expected = offset[:, 0] ** 2 + offset[:, 1] ** 2 <= radius**2
    np.testing.assert_array_equal(mask, expected)
    assert 0 < mask.sum() < cry.n_sites


def test_selection_shrinks_the_atom_count(crystal):
    full = crystal.n_atoms
    crystal.select_beam_overlap(30.0)
    assert crystal.n_selected < crystal.n_sites
    assert crystal.n_atoms < full
    assert crystal.atoms()["positions"].shape[0] == crystal.n_atoms
    crystal.clear_selection()
    assert crystal.n_atoms == full


def test_beam_direction_must_be_non_zero(crystal):
    with pytest.raises(ValueError, match="non-zero"):
        crystal.beam_overlap_mask(10.0, direction=(0, 0, 0))


def test_groups_only_list_selected_sites(crystal):
    crystal.select_beam_overlap(30.0)
    total = sum(g["n_sites"] for g in crystal.groups().values())
    assert total == crystal.n_selected


# ------------------------------------------------------------------ atoms


def test_atoms_tile_b_factors_per_site(crystal):
    data = crystal.atoms()
    per_cell = crystal.species[0].b_factors
    assert data["b_factors"].shape[0] == crystal.n_atoms
    # every site contributes one copy of the unit cell's B-factors
    np.testing.assert_allclose(data["b_factors"][: per_cell.size], per_cell)
    assert set(np.unique(data["b_factors"])) == set(np.unique(per_cell))


def test_atoms_record_which_species_each_came_from(crystal):
    data = crystal.atoms()
    counts = np.bincount(data["species"], minlength=2)
    n_per_cell = crystal.species[0].n_atoms
    np.testing.assert_array_equal(
        counts, np.bincount(crystal.site_labels, minlength=2) * n_per_cell
    )


def test_atoms_of_an_empty_selection(crystal):
    crystal.site_mask[:] = False
    data = crystal.atoms()
    assert data["positions"].shape == (0, 3)
    assert crystal.n_atoms == 0


def test_groups_expose_the_unit_cell_and_its_translations(crystal):
    groups = crystal.groups()
    assert set(groups) == {"dark", "light"}
    dark = groups["dark"]
    assert dark["unit_cell"] is crystal.species[0]
    assert dark["site_positions"].shape == (dark["n_sites"], 3)


# ------------------------------------------------------------- b-factors


def test_b_factor_helpers_reach_one_or_all_species(crystal):
    crystal.set_b_factors(10.0, species="dark")
    np.testing.assert_allclose(crystal.species[0].b_factors, 10.0)
    assert crystal.species[1].b_factors.max() > 10.0
    crystal.set_b_factors(3.0)
    for unit in crystal.species:
        np.testing.assert_allclose(unit.b_factors, 3.0)
    crystal.scale_b_factors(2.0)
    for unit in crystal.species:
        np.testing.assert_allclose(unit.b_factors, 6.0)


def test_debye_waller_delegates_to_the_species(crystal):
    q = np.array([0.0, 1.0])
    np.testing.assert_allclose(
        crystal.debye_waller(q, species="light"), crystal.species[1].debye_waller(q)
    )


# ------------------------------------------------------------------- misc


def test_copy_is_independent(crystal):
    clone = crystal.copy()
    clone.redistribute(seed=1234)
    clone.set_b_factors(1.0)
    assert not np.array_equal(clone.site_labels, crystal.site_labels)
    assert crystal.species[0].b_factors.max() > 1.0


def test_repr_reports_the_essentials(crystal):
    text = repr(crystal)
    assert "n_cells=(4, 5, 6)" in text and "dark=" in text and "random" in text


def test_write_xyz_round_trips_the_atom_count(crystal, tmp_path):
    out = tmp_path / "crystal.xyz"
    crystal.write_xyz(out)
    lines = out.read_text().splitlines()
    assert int(lines[0]) == crystal.n_atoms
    assert len(lines) == crystal.n_atoms + 2


def test_write_pdb_keeps_b_factors(crystal, tmp_path):
    gemmi = pytest.importorskip("gemmi")
    out = tmp_path / "crystal.pdb"
    crystal.select_beam_overlap(30.0)
    crystal.write_pdb(out)
    st = gemmi.read_structure(str(out))
    b_iso = [a.b_iso for ch in st[0] for r in ch for a in r]
    assert len(b_iso) == crystal.n_atoms
    np.testing.assert_allclose(
        sorted(set(np.round(b_iso, 2))),
        sorted(set(np.round(crystal.species[0].b_factors, 2))),
    )


def test_save_h5_records_the_distribution(crystal, tmp_path):
    h5py = pytest.importorskip("h5py")
    out = tmp_path / "dist.h5"
    crystal.random_orientation(rng=3)
    crystal.save_h5(out, index=7)
    with h5py.File(out, "r") as h5:
        assert h5.attrs["index"] == 7
        assert h5.attrs["mode"] == "random"
        np.testing.assert_array_equal(h5["site_labels"][:], crystal.site_labels)
        np.testing.assert_allclose(h5["rotation"][:], crystal.rotation)
        np.testing.assert_array_equal(h5["n_cells"][:], crystal.n_cells)
        assert set(h5["species"]) == {"dark", "light"}
        assert h5["species/dark"].attrs["n_sites"] == int(crystal.sites_of(0).sum())


def test_to_ase_carries_b_factors(crystal):
    pytest.importorskip("ase")
    atoms = crystal.to_ase()
    assert len(atoms) == crystal.n_atoms
    np.testing.assert_allclose(
        atoms.get_array("bfactor"), crystal.atoms()["b_factors"]
    )
    np.testing.assert_allclose(atoms.get_cell()[:], crystal.crystal_cell, atol=1e-9)
