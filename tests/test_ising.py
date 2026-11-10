# qui faccio un test della funzione energia che ho appena scritto in ising.py
import numpy as np

# from src.ising import energy
from lattice_ml_symmetries.ising import *

# creo una configurazione di spin semplice per testare la funzione

# e' importante che L sia pari! e anche multiplo di 4
L = 8  # L e' la dimensione del reticolo quadrato: L*L = numero punti nel lattice
J = 1.0  # calcolo l'energia del sistema con J=1


def test_tutti_su():
    spins = np.ones((L, L))

    # spin up
    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)
    assert E == -2 * J * L**2


def test_tutti_giu():
    # spin down
    # ora provo l'altra configuraione con energia minima: tutti -1
    spins = -np.ones((L, L))
    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)
    assert E == -2 * J * L**2


def test_alternati():
    # configurazione con energia massima: spin alternati, sia lungo le righe sia lungo le colonne [se L e' pari sul bordo sono disallineati, se e' dispari sono allineati]
    spins = np.zeros((L, L))
    for i in range(L):
        for j in range(L):
            spins[i, j] = (-1) ** (i + j)
    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)
    assert E == +2 * J * L**2


def test_domain_wall_vertical():
    # ora provo una configurazione con un domain wall verticale: metà spin up e metà spin down [se L e' pari e' esattamente al centro, altrimenti bisogna riscrivere il codice]
    # mi aspetto di avere E=E_min + L*(2*J)*2 perche' abbiamo L coppie di spin disallineati lungo il domain wall verticale e ognuno paga 2J di energia - e abbiamo due domain wall
    # non e' vero che i muri sono due come conseguenza delle condizioni periodiche al bordo, claude sta sbagliando
    # hai ragione! ovviamente sono due! ci sono due regioni di spin, una e' al centro del reticolo lungo la verticale, l'altra e' al bordo destro-sinistro
    spins = np.ones((L, L))
    spins[
        :, L // 2 :
    ] = -1  # array[a:] prende tutti gli elementi dell'array a partire dall'indice a incluso fino alla fine dell'array {se fai array[a:b] prendi gli elementi da a incluso fino a b escluso}

    # curiosita': il comando array[:] prende tutti gli elementi dell'array senza riassegnare la memoria.
    # Esempio concreto:
    # a = np.array([1, 2, 3])
    # b = a  # b e' un riferimento a a, non una copia
    # a[:] = 99
    # print(a)  # Output: [99 99 99]
    # print(b)  # Output: [99 99 99] (anche b è cambiato!)

    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)
    assert E == -2 * J * L**2 + L * 2 * J * 2


def test_domain_wall_enclosing():
    # ora provo una configurazione con un domain wall in cui tutto e' spin up eccetto una regione connessa che e' spin down
    # mi aspetto di avere E=E_min + Perimetro*(2*J) perche' abbiamo L coppie di spin disallineati lungo il perimetro e ognuno paga 2J di energia
    spins = np.ones((L, L))
    spins[L // 4 : L * 3 // 4, L // 4 : L * 3 // 4] = -1
    # questo fa si che il perimetro sia 4*(L//2) = 2*L

    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)
    assert E == -2 * J * L**2 + (2 * J) * (2 * L)

def test_delta_energy():
    # test della funzione delta_energy - faccio 10 test random
    N_test = 10
    for _ in range(N_test):
        spins = np.random.choice([-1, 1], size=(L, L))

        spins_mod = spins.copy()
        i, j = np.random.randint(0, L, size=2)

        spins_mod[i, j] *= -1  # flip the spin at (i, j)
        delta_E = energy(spins_mod, J) - energy(spins, J)

        assert delta_E == delta_energy(spins, i, j, J)