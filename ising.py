# qui creo la funzione che calcola l'energia del sistema Isind 2d su un reticolo quadrato con condizioni al contorno periodiche
# scegliere un reticolo quadrato con condizioni periodiche significa studiare un reticolo su un toro S'*S'

import numpy as np
from numba import njit  # compila le funzioni marcate @njit in codice macchina (~100x piu' veloci)

@njit
def energy(spins, J):
    # spins e' un array LxL filled by +-1 e rappresenta la configurazione del sistema
    # J e' la costante di accoppiamento (campo magnetico esterno - NO e' il termine davanti a s*s!) [per la prima versione lo tengo a 1 o 0? ora che ho capito cos'e' lo tengo generico]
    # claude consigliava di usare np.roll ma non riesco a capire esattamente cosa faccia, quindi per ora faccio a meno
    L = spins.shape[
        0
    ]  # dimensione del reticolo - do' per assunto che sia un reticolo quadrato
    E = 0.0  # inizializzo l'energia a zero

    # devo stare attento a non contare due volte i punti sul bordo
    for i in range(L):
        for j in range(L):
            # calcolo l'energia del sito (i,j) con i suoi vicini [primi vicini]
            # condizioni al contorno periodiche: il vicino a destra di (i,j) e' (i,(j+1)%L) - a % b restituisci il resto della divisione a/b (se sono interi il resto e' intero)
            # il vicino a sinistra di (i,j) e' (i,(j-1)%L)
            # il vicino sopra di (i,j) e' ((i-1)%L,j)
            # il vicino sotto di (i,j) e' ((i+1)%L,j)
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
            # E += -J * s_{i,j} * [s_{i,j+1} + s_{i,j-1} + s_{i+1,j} + s_{i-1,j}}]
            # formula dell'energia del modello di Ising

    return E / 2.0  # divido per due perche' ho contato ogni coppia di spin due volte

def energy_density(spins, J):
    # calcolo l'energia per sito del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
    # ogni link ci dice l'energia, quindi dobbiamo definirla sul reticolo "reciproco" (non son sicuro che sia il termine corretto)
    L = spins.shape[
        0
    ]  # dimensione del reticolo - do' per assunto che sia un reticolo quadrato
    links = np.zeros(
        (L, L, 2)
    )  # creo un array di zeri con dimensione LxLx2 per memorizzare l'energia dei link - ogni link ha due direzioni: orizzontale e verticale (verso destra e verso il basso)
    for i in range(L):
        for j in range(L):
            # calcolo l'energia del link (i,j) con (i,(j+1)%L) e ((i+1)%L,j) [primi vicini]
            links[i, j, 0] = (
                -J * spins[i, j] * spins[i, (j + 1) % L]
            )  # link orizzontale
            links[i, j, 1] = -J * spins[i, j] * spins[(i + 1) % L, j]  # link verticale

    return links  # restituisco l'array dei link con le energie

def energy_density_average(spins, J):
    # si puo fare in due modi: o calcolo l'energia totale e la divido per il numero di siti, oppure calcolo l'energia per sito e poi faccio la media. Qui faccio il primo metodo.
    # calcolo l'energia per sito del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
    L = spins.shape[
        0
    ]  # dimensione del reticolo - do' per assunto che sia un reticolo quadrato
    E = energy(spins, J)
    return E / (L**2)  # divido per il numero di siti nel reticolo

@njit
def delta_energy(spins, i, j, J):
    # calcolo la variazione di energia quando cambio lo spin in posizione (i, j)
    L = spins.shape[0]
    delta_E = 0 # deve essere: E(dopo il flip) - E(prima del flip)
    for k in range(4):  # 4 primi vicini
        if k == 0:
            ni, nj = (i - 1) % L, j # sinistra
        elif k == 1:
            ni, nj = (i + 1) % L, j # destra
        elif k == 2:
            ni, nj = i, (j - 1) % L # sopra
        else:
            ni, nj = i, (j + 1) % L # sotto
        delta_E += +2 * J * spins[i, j] * spins[ni, nj] # se erano allineati, ora non lo sono, quindi s*s da' -1, e il contributo al deltaE e' positivo: giusto
    return delta_E

@njit
def metropolis_sweep_once(spins, beta, J, rng):
    # tentativo sceglie un sito a caso e accetta il flip con probabilità min(1, e^(−βΔE)). Per i numeri casuali usa rng = np.random.default_rng(seed): con un seed fisso i risultati sono riproducibili.
    L = spins.shape[0]
    i, j = rng.integers(0, L, size=2)
    delta_E = delta_energy(spins, i, j, J)
    if delta_E <= 0 or rng.random() < np.exp(-beta * delta_E): # rng.random e' un numero casuale tra 0 e 1
        spins[i, j] *= -1  # flip the spin at (i, j)

    return spins  # return the updated spins after one Metropolis sweep

@njit
def metropolis_sweep(spins, beta, J, rng):
    # N tentativi. Ogni tentativo sceglie un sito a caso e accetta il flip con probabilità min(1, e^(−βΔE)). Per i numeri casuali usa rng = np.random.default_rng(seed): con un seed fisso i risultati sono riproducibili.
    # Un Sweep (passo Monte Carlo) completo consiste nel ripetere questi passaggi \(L \times L\) volte, in modo che in media ogni spin del reticolo abbia avuto la possibilità di aggiornarsi una volta. QUESTO SERVE A RENDERE I RISULTATI INDIPENDENTI DALLA DIMENSIONE DEL RETICOLO - viene chiamato Monte Carlo Step o MCS
    L = spins.shape[0]
    for _ in range(L**2):
        spins =metropolis_sweep_once(spins, beta, J, rng)
    return spins

def magnetization(spins):
    # calcolo la magnetizzazione del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
    L = spins.shape[0]
    M = np.sum(spins) / (L**2)  # sommo tutti gli spin e divido per il numero di siti nel reticolo
    return M

def wolff_step(spins, beta, J, rng): # wolff algorithm - metropolis e' troppo lento vicino al punto critico
    raise NotImplementedError  # TODO (Alessio)
