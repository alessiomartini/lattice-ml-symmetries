# qui voglio simulare l'evoluzione temporale di diverse condizioni iniziali (minimum energy state, random state, finite area domain wall state) del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
# uso (dalla cartella del repo): uv run python simulazione.py
# per ogni (L, T, stato iniziale) salva data/evoluzione_ising_L{L}_J{J}_T{T}_{stato}.npz con dentro:
#   spins: configurazioni salvate ogni `ogni_salva` sweep (per GIF e figure), forma (n, L, L), int8
#   t:     lo sweep di ogni configurazione salvata
#   e, m:  energia per sito e magnetizzazione a OGNI sweep (servono tutte per c e chi)

import numpy as np
from ising import *

lati = [8, 16, 32, 64]  # L: dimensioni del reticolo quadrato (L*L siti), per il finite-size scaling
J = 1.0  # calcolo l'energia del sistema con J=1

temperature = np.array([1.0, 1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.5, 5.0]) # temperatura del sistema [non so perche' abbiamo deciso di prendere l'interpretazione di statistical field theory e non di qft]
steps = 20000  # numero di passi di simulazione (sweep)
ogni_salva = 20  # salvo la configurazione completa solo ogni 20 sweep: 20 volte meno spazio su disco

rng = np.random.default_rng(42)


def simula(spins, T, L, nome_stato):
    # fa evolvere `spins` per `steps` sweep e salva i risultati (vedi in alto)
    salvati, t_salvati = [spins.copy()], [0]
    e, m = [energy_density_average(spins, J)], [magnetization(spins)]
    for i in range(1, steps + 1):
        spins = metropolis_sweep(spins, 1 / T, J, rng)  # modifica spins sul posto: le copie le salvo io
        e.append(energy_density_average(spins, J))
        m.append(magnetization(spins))
        if i % ogni_salva == 0:
            salvati.append(spins.copy())
            t_salvati.append(i)
    np.savez(f"data/evoluzione_ising_L{L}_J{J}_T{T}_{nome_stato}.npz",
             spins=np.array(salvati), t=np.array(t_salvati), e=np.array(e), m=np.array(m))


for L in lati:
    print(f"L = {L}")
    for T in temperature:
        # minimum energy state (freddo): tutti +1
        simula(np.ones((L, L), dtype=np.int8), T, L, "min_E_state")

        # random state (caldo)
        simula(rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)), T, L, "random_state")

        # finite area domain wall state: quadrato di -1 in un mare di +1
        spins = np.ones((L, L), dtype=np.int8)
        spins[L // 4 : L * 3 // 4, L // 4 : L * 3 // 4] = -1
        simula(spins, T, L, "finite_area_domain_wall_state")
