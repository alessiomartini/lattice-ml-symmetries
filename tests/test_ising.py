# qui faccio un test della funzione energia che ho appena scritto in ising.py
import numpy as np
#from src.ising import energy
from lattice_ml_symmetries.ising import energy

# creo una configurazione di spin semplice per testare la funzione

# e' importante che L sia pari!
L = 6 # L e' la dimensione del reticolo quadrato: L*L = numero punti nel lattice
J = 1.0 # calcolo l'energia del sistema con J=1

def test_tutti_su():
    spins = np.ones((L, L))

    # spin up
    print("Configurazione di spin:\n", spins)    
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)

def test_tutti_giu():
    # spin down
    # ora provo l'altra configuraione con energia minima: tutti -1
    spins = -np.ones((L, L))
    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)

def test_alternati():
    # configurazione con energia massima: spin alternati, sia lungo le righe sia lungo le colonne [se L e' pari sul bordo sono disallineati, se e' dispari sono allineati]
    spins = np.zeros((L, L))
    for i in range(L):
        for j in range(L):
            spins[i, j] = (-1) ** (i + j)
    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)

def test_domain_wall():
    # ora provo una configurazione con un domain wall verticale: metà spin up e metà spin down [se L e' pari e' esattamente al centro, altrimenti bisogna riscrivere il codice]
    # mi aspetto di avere E=E_min + L*(2*J) perche' abbiamo L coppie di spin disallineati lungo il domain wall verticale e ognuno paga 2J di energia
    # non e' vero che i muri sono due come conseguenza delle condizioni periodiche al bordo, claude sta sbagliando
    spins = np.ones((L, L))
    spins[:, L//2:] = -1 # array[a:] prende tutti gli elementi dell'array a partire dall'indice a incluso fino alla fine dell'array {se fai array[a:b] prendi gli elementi da a incluso fino a b escluso}

    # curiosita': il comando array[:] prende tutti gli elementi dell'array senza riassegnare la memoria. 
    # Esempio concreto:
    #a[:] = 99
    #print(a)  # Output: [99 99 99]
    #print(b)  # Output: [99 99 99] (anche b è cambiato!)

    print("Configurazione di spin:\n", spins)
    E = energy(spins, J)
    print("Energia del sistema con J=1:", E)