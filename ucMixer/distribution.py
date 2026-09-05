"""How the species of a mixed crystal are laid out over the lattice sites.

Every rule takes the integer lattice sites and the requested species fractions
and returns ``labels``, an ``(n_sites,)`` array of species indices.  Each site
gets exactly one label, and the realised counts match the requested fractions
as closely as integer arithmetic allows -- the quota split is the same
largest-remainder rule used by the earlier ``swads`` code, so a 1:3:2 request
over 100 sites gives 17:50:33.

The rules differ only in *which* sites go to which species:

``random``      sites are shuffled, so the species are interleaved at random
``layered``     contiguous slabs along one lattice axis
``core_shell``  species 0 forms a core, the rest form shells around it
``clustered``   compact domains of a chosen average size, randomly placed
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = [
    "MODES",
    "quotas",
    "random_split",
    "layered",
    "core_shell",
    "clustered",
    "assign_sites",
]

MODES = ("random", "layered", "core_shell", "clustered")


def _as_rng(seed) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def quotas(n_sites: int, fractions: Sequence[float]) -> np.ndarray:
    """Number of sites per species, summing exactly to ``n_sites``.

    ``fractions`` are relative weights and need not sum to one; ``(1, 3, 2)``
    and ``(0.1667, 0.5, 0.3333)`` give the same answer.  Leftover sites from the
    integer division go to the first species, then the second, and so on --
    the same rule as ``swads.utils.split_by_ratio``, kept so distributions
    generated before and after this package agree.
    """
    fractions = np.asarray(fractions, dtype=float)
    if fractions.ndim != 1 or fractions.size == 0:
        raise ValueError("fractions must be a non-empty 1-D sequence")
    if np.any(fractions < 0):
        raise ValueError(f"fractions must be non-negative, got {fractions!r}")
    total = fractions.sum()
    if total <= 0:
        raise ValueError("fractions must not sum to zero")

    n_sites = int(n_sites)
    sizes = (n_sites * fractions // total).astype(int)
    remainder = n_sites - int(sizes.sum())
    for i in range(remainder):
        sizes[i % sizes.size] += 1
    return sizes


def _labels_from_order(order: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Hand out consecutive runs of ``order`` to each species in turn."""
    labels = np.empty(order.size, dtype=int)
    start = 0
    for species, size in enumerate(sizes):
        labels[order[start : start + size]] = species
        start += size
    return labels


def _check(labels: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=sizes.size)
    if not np.array_equal(counts, sizes):
        raise AssertionError(
            f"distribution rule produced counts {counts.tolist()} "
            f"but the quotas are {sizes.tolist()}"
        )
    return labels


def random_split(n_sites: int, fractions: Sequence[float], seed=None) -> np.ndarray:
    """Assign sites to species at random, with exact per-species counts."""
    sizes = quotas(n_sites, fractions)
    order = _as_rng(seed).permutation(int(n_sites))
    return _check(_labels_from_order(order, sizes), sizes)


def layered(
    site_ijk: np.ndarray, fractions: Sequence[float], axis: int = 2, seed=None
) -> np.ndarray:
    """Contiguous slabs along a lattice axis, species 0 at the low end.

    Sites sharing a plane are kept together, so a slab boundary falls between
    two lattice planes unless a species' quota lands mid-plane.
    """
    site_ijk = np.asarray(site_ijk)
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")
    sizes = quotas(site_ijk.shape[0], fractions)
    # stable sort on the chosen axis; ties keep their lattice order
    order = np.argsort(site_ijk[:, axis], kind="stable")
    return _check(_labels_from_order(order, sizes), sizes)


def core_shell(
    site_ijk: np.ndarray,
    fractions: Sequence[float],
    basis: np.ndarray | None = None,
    seed=None,
) -> np.ndarray:
    """Concentric shells, species 0 filling the core.

    Distances are measured from the centre of the lattice block.  With
    ``basis`` (a (3, 3) array of lattice vectors as rows) the shells are
    spherical in real space; without it they are spherical in lattice-index
    space, which is only the same thing for a cubic cell.
    """
    site_ijk = np.asarray(site_ijk, dtype=float)
    sizes = quotas(site_ijk.shape[0], fractions)
    coords = site_ijk if basis is None else site_ijk @ np.asarray(basis, dtype=float)
    radii = np.linalg.norm(coords - coords.mean(axis=0), axis=1)
    order = np.argsort(radii, kind="stable")
    return _check(_labels_from_order(order, sizes), sizes)


def clustered(
    site_ijk: np.ndarray,
    fractions: Sequence[float],
    n_domains: int = 8,
    seed=None,
    basis: np.ndarray | None = None,
) -> np.ndarray:
    """Compact domains of a single species, randomly placed.

    ``n_domains`` seed points are scattered over the lattice and every site
    joins its nearest seed, giving a Voronoi tessellation.  Whole domains are
    then handed to species in a random order until each quota is met; only the
    one domain that straddles a quota boundary is split, and the sites it gives
    up are the ones furthest from its own seed, so the pieces stay compact.

    More domains means finer mixing: ``n_domains=1`` puts each species in a
    single block, ``n_domains=n_sites`` degenerates to :func:`random_split`.
    """
    site_ijk = np.asarray(site_ijk, dtype=float)
    n_sites = site_ijk.shape[0]
    sizes = quotas(n_sites, fractions)
    rng = _as_rng(seed)

    n_domains = int(n_domains)
    if n_domains < 1:
        raise ValueError(f"n_domains must be >= 1, got {n_domains}")
    n_domains = min(n_domains, n_sites)

    coords = site_ijk if basis is None else site_ijk @ np.asarray(basis, dtype=float)
    seeds = coords[rng.choice(n_sites, size=n_domains, replace=False)]
    d2 = ((coords[:, None, :] - seeds[None, :, :]) ** 2).sum(axis=2)  # (N, n_domains)
    domain_of = np.argmin(d2, axis=1)
    dist_to_own_seed = d2[np.arange(n_sites), domain_of]

    # Sites ordered domain by domain (domains in random order), and within a
    # domain from the seed outwards, so a split domain sheds its outer sites.
    order = np.lexsort((dist_to_own_seed, rng.permutation(n_domains)[domain_of]))
    return _check(_labels_from_order(order, sizes), sizes)


def assign_sites(
    site_ijk: np.ndarray,
    fractions: Sequence[float],
    mode: str = "random",
    seed=None,
    **kwargs,
) -> np.ndarray:
    """Dispatch to one of :data:`MODES`; see the per-rule docstrings."""
    site_ijk = np.asarray(site_ijk)
    if mode == "random":
        return random_split(site_ijk.shape[0], fractions, seed=seed, **kwargs)
    if mode == "layered":
        return layered(site_ijk, fractions, seed=seed, **kwargs)
    if mode == "core_shell":
        return core_shell(site_ijk, fractions, seed=seed, **kwargs)
    if mode == "clustered":
        return clustered(site_ijk, fractions, seed=seed, **kwargs)
    raise ValueError(f"unknown distribution mode {mode!r}; expected one of {MODES}")
