# Tests of the energy functions in ising.py on configurations with known energy.
import numpy as np

from ising import delta_energy, energy, metropolis_sweep, wolff_step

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

def test_wolff_1():
    # test that the wolff algorithm at infinite temperature (p=0) flips nothing except for the picked one
    rng = np.random.default_rng(0)

    spins = np.ones((L, L))
    spins, cluster_size = wolff_step(spins, 0.0, 1.0, rng)
    assert cluster_size == 1

    spins = -np.ones((L, L))
    spins, cluster_size = wolff_step(spins, 0.0, 1.0, rng)
    assert cluster_size == 1

def test_wolff_1_bis():
    # test that the wolff algorithm at zero temperature (p=1) flips all the spins if we start with all +1 or all -1
    # i can't understand, if the temperature is zero, why this algorithm wants to flip all the spins of the ground state?
    # it should stay in the ground state, right?
    rng = np.random.default_rng(0)

    spins = np.ones((L, L))
    spins, cluster_size = wolff_step(spins, 10000000.0, 1.0, rng)
    assert cluster_size == L * L
    assert np.all(spins == -1)

    spins = -np.ones((L, L))
    spins, cluster_size = wolff_step(spins, 10000000.0, 1.0, rng)
    assert cluster_size == L * L
    assert np.all(spins == 1)

def test_wolff_2():
    # test that the wolff algorithm agrees with metropolis for L=16 and T=1.5
    # checks that <e> after termalization agrees within 1% --- actually i am not sure how to decide the confidence interval
    rng = np.random.default_rng(0)
    T = 1.5
    L = 16

    spins_wolff = np.ones((L, L))
    spins_metropolis = np.ones((L, L))

    n_steps = 500

    e_wolff = np.zeros(n_steps)
    e_metropolis = np.zeros(n_steps)
    for i in range(n_steps):
        spins_wolff, _ = wolff_step(spins_wolff, 1/T, 1.0, rng)
        e_wolff[i] = energy(spins_wolff, J)/L**2    # energy density
        spins_metropolis = metropolis_sweep(spins_metropolis, 1/T, 1.0, rng)
        e_metropolis[i] = energy(spins_metropolis, J)/L**2

    print(f"Energy density wolff: {np.mean(e_wolff[100:])}")
    print(f"Energy density metropolis: {np.mean(e_metropolis[100:])}")

    energy_wolff = np.mean(e_wolff[100:])
    energy_metropolis = np.mean(e_metropolis[100:])
    assert abs(energy_wolff - energy_metropolis) < 0.1, f"Energy density difference: {abs(energy_wolff - energy_metropolis)}, wolff: {energy_wolff}, metropolis: {energy_metropolis}"

    