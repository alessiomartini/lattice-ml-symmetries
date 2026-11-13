# 2D Ising model on an L x L square lattice with periodic boundary conditions.
# Periodic boundary conditions mean the lattice lives on a torus S^1 x S^1.
#
# H = -J * sum_<ij> s_i s_j,  s_i = +-1,  sum over nearest-neighbour pairs.

import numpy as np
from numba import njit  # compiles the @njit functions to machine code (~100x faster)


@njit
def energy(spins, J):
    # spins: L x L array of +-1, the configuration of the system.
    # J: coupling constant, the coefficient in front of s_i s_j (not an external field).
    L = spins.shape[0]  # assumes a square lattice
    E = 0.0

    for i in range(L):
        for j in range(L):
            # nearest neighbours of (i, j) with periodic boundary conditions
            # (a % b is the remainder of a / b, so index L wraps to 0 and -1 wraps to L-1):
            #   right (i, (j+1)%L), left (i, (j-1)%L), up ((i-1)%L, j), down ((i+1)%L, j)
            E += (
                -J
                * spins[i, j]
                * (
                    spins[i, (j + 1) % L]
                    + spins[i, (j - 1) % L]
                    + spins[(i + 1) % L, j]
                    + spins[(i - 1) % L, j]
                )
            )
            # E += -J * s_{i,j} * [s_{i,j+1} + s_{i,j-1} + s_{i+1,j} + s_{i-1,j}]

    return E / 2.0  # every pair was counted twice


def energy_density(spins, J):
    # Energy of every link. The energy lives on the links (bonds), not on the sites:
    # each site (i, j) owns two links, to the right and downwards.
    L = spins.shape[0]  # assumes a square lattice
    links = np.zeros((L, L, 2))  # [..., 0] = horizontal link, [..., 1] = vertical link
    for i in range(L):
        for j in range(L):
            links[i, j, 0] = -J * spins[i, j] * spins[i, (j + 1) % L]  # horizontal link
            links[i, j, 1] = -J * spins[i, j] * spins[(i + 1) % L, j]  # vertical link

    return links


def energy_density_average(spins, J):
    # Energy per site. Two equivalent ways: total energy / number of sites, or the
    # average of the local energies. Here the first one.
    L = spins.shape[0]  # assumes a square lattice
    E = energy(spins, J)
    return E / (L**2)


@njit
def delta_energy(spins, i, j, J):
    # Energy change when the spin at (i, j) is flipped: E(after flip) - E(before flip).
    L = spins.shape[0]
    delta_E = 0
    for k in range(4):  # 4 nearest neighbours
        if k == 0:
            ni, nj = (i - 1) % L, j  # up
        elif k == 1:
            ni, nj = (i + 1) % L, j  # down
        elif k == 2:
            ni, nj = i, (j - 1) % L  # left
        else:
            ni, nj = i, (j + 1) % L  # right
        # an aligned pair (s*s = +1) becomes anti-aligned: its energy goes from -J to +J, i.e. +2J
        delta_E += +2 * J * spins[i, j] * spins[ni, nj]
    return delta_E


@njit
def metropolis_sweep_once(spins, beta, J, rng):
    # One Metropolis update: pick a random site and flip it with probability min(1, e^(-beta dE)).
    # rng = np.random.default_rng(seed): a fixed seed makes the results reproducible.
    L = spins.shape[0]
    i, j = rng.integers(0, L, size=2)
    delta_E = delta_energy(spins, i, j, J)
    if delta_E <= 0 or rng.random() < np.exp(-beta * delta_E):  # rng.random() is uniform in [0, 1)
        spins[i, j] *= -1

    return spins


@njit
def metropolis_sweep(spins, beta, J, rng):
    # One sweep (Monte Carlo step, MCS) = L*L single-site updates, so that on average every spin
    # gets one chance to flip. Measuring time in sweeps makes it independent of the lattice size.
    # Modifies spins in place.
    L = spins.shape[0]
    for _ in range(L**2):
        spins = metropolis_sweep_once(spins, beta, J, rng)
    return spins


def magnetization(spins):
    # magnetization per site: sum of all spins / number of sites
    L = spins.shape[0]
    M = np.sum(spins) / (L**2)
    return M


# big difference between wolff and metropolis is that metropolis has a local updating rule (single spin flip)
# while wolff has a cluster updating rule (flip all spins in a cluster): non-local update
def wolff_step(spins, beta, J, rng):
    # Wolff cluster algorithm: Metropolis is too slow close to the critical point.
    L = spins.shape[0] # as usual
    # vector that contains the indices of the spins that are part of the cluster, it will be filled by the algorithm
    # extract 2 random numbers between 0 and L
    i, j = rng.integers(0, L, size=2)
    indices = [[i, j]]
    # boolean 2d array to remember which spins have been added to the cluster
    visited = np.zeros((L, L), dtype=bool)
    visited[i, j] = True

    for index in indices: # i believe that this works. appending a new element before the loop ends, makes it pick the new elements as well
        i, j = index
        for k in range(4):  # span over 4 nearest neighbours
            if k == 0:
                ni, nj = (i - 1) % L, j  # up
            elif k == 1:
                ni, nj = (i + 1) % L, j  # down
            elif k == 2:
                ni, nj = i, (j - 1) % L  # left
            else:
                ni, nj = i, (j + 1) % L  # right

            if (spins[i,j]*spins[ni,nj] == 1) and (rng.random() < 1-np.exp(-2*beta * J)) and (visited[ni,nj] == False): # does rng.random extract between 0 and 1? yes
                indices.append([ni,nj])
                visited[ni, nj] = True
                # i think i might be double counting some spins, but that is what we want
    
    # flip all spins in the cluster
    for index in indices:
        i, j = index
        spins[i, j] *= -1
    
    return spins, len(indices)
