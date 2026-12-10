"""Metropolis time evolution of the 2D Ising model for every lattice size L, temperature T and initial state.

Usage (from the repo folder): uv run python -m src.simulate   (~30 min)
For every (L, T, initial state) it saves data/ising_L{L}_J{J}_T{T}_{state}.npz containing:
  spins: configurations saved every `save_every` sweeps (for GIFs and figures), shape (n, L, L), int8
  t:     the sweep of each saved configuration
  e, m:  energy per site and magnetization at EVERY sweep (all needed for c and chi)

Three initial states, to see how the system forgets where it started: all +1 (cold), random (hot), and a
square domain of -1 in a sea of +1. Several L, to see the transition sharpen as L grows (finite-size scaling).
"""
import numpy as np

from .ising import energy_density_average, magnetization, metropolis_sweep

sizes = [8, 16, 32, 64]  # L: linear size of the square lattice (L*L sites), for finite-size scaling
J = 1.0

temperatures = np.array([1.0, 1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.5, 5.0])
steps = 20000  # number of sweeps
save_every = 20  # store the full configuration only every 20 sweeps: 20x less disk space

rng = np.random.default_rng(42)


def simulate(spins, T, L, state_name):
    """Evolve `spins` for `steps` sweeps at temperature T and save the results (see above)."""
    saved, t_saved = [spins.copy()], [0]
    e, m = [energy_density_average(spins, J)], [magnetization(spins)]
    for i in range(1, steps + 1):
        spins = metropolis_sweep(spins, 1 / T, J, rng)  # in place: copies are made when saving
        e.append(energy_density_average(spins, J))
        m.append(magnetization(spins))
        if i % save_every == 0:
            saved.append(spins.copy())
            t_saved.append(i)
    np.savez(f"data/ising_L{L}_J{J}_T{T}_{state_name}.npz",
             spins=np.array(saved), t=np.array(t_saved), e=np.array(e), m=np.array(m))


if __name__ == "__main__":
    for L in sizes:
        print(f"L = {L}")
        for T in temperatures:
            # minimum-energy state (cold start): all +1
            simulate(np.ones((L, L), dtype=np.int8), T, L, "min_E_state")

            # random state (hot start)
            simulate(rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)), T, L, "random_state")

            # finite-area domain wall: a square of -1 in a sea of +1
            spins = np.ones((L, L), dtype=np.int8)
            spins[L // 4 : L * 3 // 4, L // 4 : L * 3 // 4] = -1
            simulate(spins, T, L, "finite_area_domain_wall_state")
