# Tests of the energy functions in ising.py on configurations with known energy.
import numpy as np

from ising import delta_energy, energy

L = 8  # linear lattice size; must be even (and a multiple of 4 for the square domain)
J = 1.0


def test_all_up():
    # ground state: E_min = -2 J L^2 (2 links per site, each -J)
    spins = np.ones((L, L))
    assert energy(spins, J) == -2 * J * L**2


def test_all_down():
    # the other ground state (Z2 symmetry s -> -s): same energy
    spins = -np.ones((L, L))
    assert energy(spins, J) == -2 * J * L**2


def test_checkerboard():
    # maximum energy: spins alternate along rows and columns. With L even the pattern also
    # alternates across the periodic boundary, so every link is anti-aligned.
    spins = np.zeros((L, L))
    for i in range(L):
        for j in range(L):
            spins[i, j] = (-1) ** (i + j)
    assert energy(spins, J) == +2 * J * L**2


def test_domain_wall_vertical():
    # half up, half down. Every broken link costs 2J. On the torus there are TWO vertical walls:
    # one in the middle and one across the periodic left/right boundary, each with L broken links.
    spins = np.ones((L, L))
    spins[:, L // 2 :] = -1  # a[k:] = from index k (included) to the end
    assert energy(spins, J) == -2 * J * L**2 + L * 2 * J * 2


def test_domain_wall_enclosing():
    # a square of -1 in a sea of +1: E = E_min + 2J * perimeter, perimeter = 4 * (L/2) = 2L
    spins = np.ones((L, L))
    spins[L // 4 : L * 3 // 4, L // 4 : L * 3 // 4] = -1
    assert energy(spins, J) == -2 * J * L**2 + (2 * J) * (2 * L)


def test_delta_energy():
    # delta_energy must equal the difference of two full energy evaluations (10 random cases)
    rng = np.random.default_rng(0)
    for _ in range(10):
        spins = rng.choice([-1, 1], size=(L, L))
        i, j = rng.integers(0, L, size=2)
        flipped = spins.copy()
        flipped[i, j] *= -1
        assert energy(flipped, J) - energy(spins, J) == delta_energy(spins, i, j, J)
