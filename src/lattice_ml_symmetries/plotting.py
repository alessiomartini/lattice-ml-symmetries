import numpy as np
from matplotlib.collections import PolyCollection

from lattice_ml_symmetries.ising import energy_density

def visualization_configuration(spins, ax):
    # visualizzo l'energia per sito del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
    # faccio un reticolo grande il doppio cosi sul sottoreticolo quadrato ogni 2 punti metto spin, mentre nei punti intermedi metto l'energia dei link
    L = spins.shape[0]

    # Create (x, y) coordinates for every lattice site
    x, y = np.meshgrid(np.arange(L), np.arange(L))

    # 1. Draw the underlying lattice grid lines (bonds)
    ax.set_xticks(np.arange(L))
    ax.set_yticks(np.arange(L))
    ax.grid(True, color='lightgray', linestyle='-', zorder=1)

    # 2. Plot the sites on top (zorder=2 puts them above the lines)
    ax.scatter(
        x, y,
        c=spins,           # bianco = +1, nero = -1 (come in visualization_energy)
        cmap='gray', vmin=-1, vmax=1, edgecolors='dimgray',
        zorder=2
    )

    # Add padding around the edges and keep squares proportional
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(-0.5, L - 0.5)
    ax.set_aspect('equal')
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.invert_yaxis()  # riga 0 in alto, come in visualization_energy

def visualization_energy(spins, J, ax):
    # visualizzo l'energia per sito del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
    # faccio un reticolo grande il doppio cosi sul sottoreticolo quadrato ogni 2 punti metto spin, mentre nei punti intermedi metto l'energia dei link
    L = spins.shape[0]
    links = energy_density(spins, J)  # calcolo l'energia per link del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche

    # Create (x, y) coordinates for every lattice site
    x, y = np.meshgrid(np.arange(L), np.arange(L))

    # 1. Ogni link e' un rombo con angoli di 60 e 120 gradi: la diagonale lunga (= 1, il passo
    #    del reticolo) va da un sito al vicino, la diagonale corta e' 1/sqrt(3).
    #    links[i, j, 0] collega (i, j) a (i, j+1): orizzontale; links[i, j, 1] collega (i, j) a (i+1, j): verticale.
    #    Con le condizioni periodiche i link dell'ultima colonna/riga escono dal bordo (verso la copia del sito 0).
    w = 0.5 / np.sqrt(3)  # meta' della diagonale corta
    rombi, energie = [], []
    for i in range(L):
        for j in range(L):
            rombi.append([(j, i), (j + 0.5, i + w), (j + 1, i), (j + 0.5, i - w)])  # orizzontale
            energie.append(links[i, j, 0])
            rombi.append([(j, i), (j + w, i + 0.5), (j, i + 1), (j - w, i + 0.5)])  # verticale
            energie.append(links[i, j, 1])
    rombi = PolyCollection(
        rombi, array=np.array(energie), cmap="RdYlGn_r", clim=(-abs(J), abs(J)), edgecolor="none", zorder=1
    )
    ax.add_collection(rombi)
    ax.figure.colorbar(rombi, ax=ax, ticks=[-abs(J), abs(J)], label="energia del link", shrink=0.8)

    # 2. Siti sopra i rombi: bianco = +1, nero = -1 (colori diversi da quelli dei link)
    #ax.scatter(x, y, c=spins, cmap="gray", vmin=-1, vmax=1, edgecolors="dimgray", s=60, zorder=2)

    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(-0.5, L + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.invert_yaxis()  # riga 0 in alto, come quando si stampa l'array