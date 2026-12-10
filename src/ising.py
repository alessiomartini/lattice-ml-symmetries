"""2D Ising model on an L x L square lattice with periodic boundaries (a torus): energy and Monte Carlo.

    H = -J sum_<ij> s_i s_j,   s_i = +-1,   sum over nearest-neighbour pairs (each pair once)

Intuition: every aligned neighbour pair lowers the energy by J. At low temperature the spins align
(ordered phase, |m| ~ 1, two vacua m > 0 and m < 0 related by the Z2 symmetry s -> -s); at high temperature
entropy wins and m ~ 0. The transition is at T_c = 2 / ln(1 + sqrt 2) ~ 2.269 (Onsager, J = k_B = 1).

Monte Carlo samples configurations with probability ∝ exp(-E/T):
- Metropolis: flip one spin at a time, accept with probability min(1, exp(-beta dE)). Local, simple,
  but slow near T_c, where correlated domains are large and one flip barely changes them.
- Wolff: grow a cluster of aligned spins and flip it all at once. Near T_c the clusters have the size of
  the domains, so one step decorrelates the system much faster (critical_slowing_down.py).

`@njit` (numba) compiles a function to machine code the first time it is called: the Python loops
below then run ~100x faster.
"""
import numpy as np
from numba import njit


@njit
def energy(spins, J):
    """Total energy. Every site counts its right and lower neighbour, so each link is counted once.
    `% L` wraps the index around the torus: L -> 0."""
    L = spins.shape[0]
    E = 0.0
    for i in range(L):
        for j in range(L):
            E += -J * spins[i, j] * (spins[i, (j + 1) % L] + spins[(i + 1) % L, j])
    return E


def energy_density(spins, J):
    """Energy of every link, shape (L, L, 2): [..., 0] horizontal (to the right), [..., 1] vertical (down).
    The energy lives on the links (bonds), not on the sites; used to draw domain walls."""
    L = spins.shape[0]
    links = np.zeros((L, L, 2))
    for i in range(L):
        for j in range(L):
            links[i, j, 0] = -J * spins[i, j] * spins[i, (j + 1) % L]
            links[i, j, 1] = -J * spins[i, j] * spins[(i + 1) % L, j]
    return links


def energy_density_average(spins, J):
    """Energy per site, E / L^2."""
    return energy(spins, J) / spins.size


@njit
def delta_energy(spins, i, j, J):
    """E(after flipping (i, j)) - E(before). Only the 4 links of (i, j) change: each aligned link goes
    from -J to +J (+2J), each anti-aligned one from +J to -J (-2J). So dE = 2 J s_ij * (sum of neighbours).
    O(1) instead of the O(L^2) of two full energy evaluations: this is what makes Metropolis cheap."""
    L = spins.shape[0]
    neighbours = (spins[(i - 1) % L, j] + spins[(i + 1) % L, j]
                  + spins[i, (j - 1) % L] + spins[i, (j + 1) % L])
    return 2 * J * spins[i, j] * neighbours


@njit
def metropolis_sweep_once(spins, beta, J, rng):
    """One Metropolis update: pick a random site, flip it with probability min(1, exp(-beta dE)).

    Moves that lower the energy are always accepted; uphill moves sometimes, more often at high T.
    This choice satisfies detailed balance, so the chain samples exp(-beta E)."""
    L = spins.shape[0]
    i, j = rng.integers(0, L, size=2)
    dE = delta_energy(spins, i, j, J)
    if dE <= 0 or rng.random() < np.exp(-beta * dE):  # rng.random(): uniform in [0, 1)
        spins[i, j] *= -1
    return spins


@njit
def metropolis_sweep(spins, beta, J, rng):
    """One sweep = L^2 single-site updates: on average every spin gets one chance to flip.
    Measuring time in sweeps makes it comparable across lattice sizes. Modifies spins in place."""
    for _ in range(spins.size):
        spins = metropolis_sweep_once(spins, beta, J, rng)
    return spins


def magnetization(spins):
    """Magnetization per site, m = sum(s) / L^2, in [-1, 1]."""
    return np.sum(spins) / spins.size


def wolff_step(spins, beta, J, rng):
    """One Wolff cluster update. Returns (spins, cluster size).

    Start from a random site; add each aligned neighbour with probability p = 1 - exp(-2 beta J);
    repeat from every newly added site; flip the whole cluster. With this p the move is always accepted
    and still satisfies detailed balance (Wolff 1989): the bonds left unaccepted pay exactly the energy
    cost of the flip. Limits: beta = 0 gives p = 0 (cluster = 1 site); beta -> inf gives p = 1 (the cluster
    is the whole aligned domain)."""
    L = spins.shape[0]
    p_add = 1 - np.exp(-2 * beta * J)
    i, j = rng.integers(0, L, size=2)
    cluster = [(i, j)]
    in_cluster = np.zeros((L, L), dtype=bool)  # each site can join at most once
    in_cluster[i, j] = True
    for i, j in cluster:  # the list grows while we loop over it: a breadth-first search
        for ni, nj in (((i - 1) % L, j), ((i + 1) % L, j), (i, (j - 1) % L), (i, (j + 1) % L)):
            # order of the tests matters only for reproducibility: rng is called for aligned neighbours only
            if spins[i, j] * spins[ni, nj] == 1 and rng.random() < p_add and not in_cluster[ni, nj]:
                cluster.append((ni, nj))
                in_cluster[ni, nj] = True
    for i, j in cluster:
        spins[i, j] *= -1
    return spins, len(cluster)
