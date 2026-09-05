import numpy as np
import pytest

from ucMixer.cell import lattice_sites
from ucMixer.distribution import (
    MODES,
    assign_sites,
    clustered,
    core_shell,
    layered,
    quotas,
    random_split,
)

SITES = lattice_sites((10, 10, 10))


def test_quotas_match_the_legacy_largest_remainder_rule():
    # the split_by_ratio behaviour this package inherits: 1:3:2 over 100 sites
    np.testing.assert_array_equal(quotas(100, (1, 3, 2)), [17, 50, 33])
    assert quotas(100, (1, 3, 2)).sum() == 100


@pytest.mark.parametrize("fractions", [(1.0,), (0.7, 0.3), (1, 3, 2), (0.25, 0.25, 0.5)])
@pytest.mark.parametrize("n_sites", [1, 7, 100, 1000])
def test_quotas_always_sum_to_n_sites(n_sites, fractions):
    sizes = quotas(n_sites, fractions)
    assert sizes.sum() == n_sites
    assert np.all(sizes >= 0)


def test_quotas_are_within_one_site_of_the_exact_fractions():
    sizes = quotas(1000, (0.7, 0.3))
    np.testing.assert_allclose(sizes / 1000, [0.7, 0.3], atol=1e-3)


def test_quotas_reject_bad_fractions():
    with pytest.raises(ValueError):
        quotas(10, ())
    with pytest.raises(ValueError):
        quotas(10, (0.0, 0.0))
    with pytest.raises(ValueError):
        quotas(10, (-1.0, 2.0))


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_covers_every_site_exactly_once(mode):
    labels = assign_sites(SITES, (0.7, 0.3), mode=mode, seed=0)
    assert labels.shape == (SITES.shape[0],)
    np.testing.assert_array_equal(
        np.bincount(labels, minlength=2), quotas(SITES.shape[0], (0.7, 0.3))
    )
    assert set(np.unique(labels)) <= {0, 1}


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_is_reproducible_from_its_seed(mode):
    a = assign_sites(SITES, (0.7, 0.3), mode=mode, seed=11)
    b = assign_sites(SITES, (0.7, 0.3), mode=mode, seed=11)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mode", ["random", "clustered"])
def test_stochastic_modes_change_with_the_seed(mode):
    a = assign_sites(SITES, (0.7, 0.3), mode=mode, seed=11)
    b = assign_sites(SITES, (0.7, 0.3), mode=mode, seed=12)
    assert not np.array_equal(a, b)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown distribution mode"):
        assign_sites(SITES, (1.0,), mode="spiral")


def test_random_split_interleaves_the_species():
    labels = random_split(1000, (0.5, 0.5), seed=3)
    # a random split has many boundaries; a layered one would have exactly one
    changes = np.count_nonzero(np.diff(labels))
    assert changes > 300


def test_layered_gives_contiguous_slabs_along_the_axis():
    labels = layered(SITES, (0.5, 0.5), axis=2)
    z_lower = set(SITES[labels == 0][:, 2].tolist())
    z_upper = set(SITES[labels == 1][:, 2].tolist())
    assert z_lower == set(range(5))
    assert z_upper == set(range(5, 10))


def test_layered_respects_the_chosen_axis():
    for axis in (0, 1, 2):
        labels = layered(SITES, (0.3, 0.7), axis=axis)
        low = SITES[labels == 0][:, axis]
        high = SITES[labels == 1][:, axis]
        assert low.max() <= high.min()


def test_layered_rejects_a_bad_axis():
    with pytest.raises(ValueError, match="axis must be"):
        layered(SITES, (0.5, 0.5), axis=3)


def test_core_shell_puts_the_innermost_sites_in_species_zero():
    labels = core_shell(SITES, (0.3, 0.7))
    centre = SITES.mean(axis=0)
    radii = np.linalg.norm(SITES - centre, axis=1)
    assert radii[labels == 0].max() <= radii[labels == 1].min()


def test_core_shell_in_real_space_follows_the_lattice_vectors():
    # a strongly anisotropic cell: the "sphere" is an ellipsoid in index space
    basis = np.diag([1.0, 1.0, 10.0])
    labels = core_shell(SITES, (0.3, 0.7), basis=basis)
    coords = SITES @ basis
    radii = np.linalg.norm(coords - coords.mean(axis=0), axis=1)
    assert radii[labels == 0].max() <= radii[labels == 1].min()
    # and it differs from the index-space answer
    assert not np.array_equal(labels, core_shell(SITES, (0.3, 0.7)))


def test_clustered_produces_compact_domains():
    labels = clustered(SITES, (0.5, 0.5), n_domains=8, seed=5)
    # neighbours in a clustered arrangement agree far more often than at random
    def agreement(lab):
        cube = lab.reshape(10, 10, 10)
        return np.mean(cube[:-1] == cube[1:])

    assert agreement(labels) > agreement(random_split(1000, (0.5, 0.5), seed=5))


def test_clustered_with_one_domain_is_a_single_block():
    labels = clustered(SITES, (0.5, 0.5), n_domains=1, seed=0)
    np.testing.assert_array_equal(np.bincount(labels), [500, 500])


def test_clustered_rejects_a_bad_domain_count():
    with pytest.raises(ValueError, match="n_domains must be"):
        clustered(SITES, (0.5, 0.5), n_domains=0)


def test_clustered_caps_the_domain_count_at_the_site_count():
    small = lattice_sites((2, 2, 2))
    labels = clustered(small, (0.5, 0.5), n_domains=100, seed=0)
    np.testing.assert_array_equal(np.bincount(labels), [4, 4])


def test_a_single_species_takes_every_site():
    labels = assign_sites(SITES, (1.0,), mode="random", seed=0)
    assert np.all(labels == 0)
