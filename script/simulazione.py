# qui voglio simulare l'evoluzione temporale di diverse condizioni iniziali (minimum energy state, maximum energy state, random state, finite area domain wall state) del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche

import numpy as np
from lattice_ml_symmetries.ising import *

L = 32  # L e' la dimensione del reticolo quadrato: L*L = numero punti nel lattice
J = 1.0  # calcolo l'energia del sistema con J=1

temperature = np.linspace(0.1, 5.0, 10) # temperatura del sistema [non so perche' abbiamo deciso di prendere l'interpretazione di statistical field theory e non di qft]
steps = 200 # numero di passi di simulazione

rng = np.random.default_rng(42)

# minimum energy state
for T in temperature:
    spins_history = np.zeros((steps+1, L, L))
    spins_history[0 ,: ,:] = np.ones((L, L))

    for i in range(steps):
        spins_history[i+1, :, :] = metropolis_sweep(spins_history[i, :, :], 1/T, J, rng)

    np.save("data/evoluzione_ising_J{}_T{}_max_E_state.npy".format(J, T), spins_history)


# maximum energy state
for T in temperature:
    spins_history = np.zeros((steps+1, L, L))
    for i in range(L):
            for j in range(L):
                spins_history[0, i, j] = (-1) ** (i + j)

    for i in range(steps):
        spins_history[i+1, :, :] = metropolis_sweep(spins_history[i, :, :], 1/T, J, rng)

    np.save("data/evoluzione_ising_J{}_T{}_min_E_state.npy".format(J, T), spins_history)


# random state
for T in temperature:
    spins_history = np.zeros((steps+1, L, L))
    spins_history[0, :, :] = np.random.choice([-1, 1], size=(L, L))

    for i in range(steps):
        spins_history[i+1, :, :] = metropolis_sweep(spins_history[i, :, :], 1/T, J, rng)

    np.save("data/evoluzione_ising_J{}_T{}_random_state.npy".format(J, T), spins_history)


# finite area domain wall state
for T in temperature:
    spins_history = np.zeros((steps+1, L, L))
    spins_history[0, L // 4 : L * 3 // 4, L // 4 : L * 3 // 4] = -1

    for i in range(steps):
        spins_history[i+1, :, :] = metropolis_sweep(spins_history[i, :, :], 1/T, J, rng)

    np.save("data/evoluzione_ising_J{}_T{}_finite_area_domain_wall_state.npy".format(J, T), spins_history)


