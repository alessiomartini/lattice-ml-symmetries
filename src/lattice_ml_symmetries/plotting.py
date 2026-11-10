import matplotlib.pyplot as plt
import numpy as np
from lattice_ml_symmetries.ising import *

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
        c=spins,           # Color by spin value (-1 or +1)
        cmap='coolwarm',     # Blue for -1, Red for +1
        zorder=2
    )

    # Add padding around the edges and keep squares proportional
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(-0.5, L - 0.5)
    ax.set_aspect('equal')
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)

def visualization_energy(spins, J, ax):
    # visualizzo l'energia per sito del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche
    # faccio un reticolo grande il doppio cosi sul sottoreticolo quadrato ogni 2 punti metto spin, mentre nei punti intermedi metto l'energia dei link
    L = spins.shape[0]
    links = energy_density(spins, J)  # calcolo l'energia per link del sistema Ising 2d su un reticolo quadrato con condizioni al contorno periodiche

    # Create (x, y) coordinates for every lattice site
    x, y = np.meshgrid(np.arange(L), np.arange(L))

    # 1. Draw the underlying lattice grid lines (bonds)
    ax.set_xticks(np.arange(L))
    ax.set_yticks(np.arange(L))
    ax.grid(True, color='lightgray', linestyle='-', zorder=1)

    # 2. Link orizzontali e verticali nei punti intermedi (zorder=2)
    # Nota: se links[:, :, 0] è verticale e links[:, :, 1] orizzontale, inverti i due indici
    sc = ax.scatter(
        x + 0.5, y,
        c=links[:, :, 0],
        cmap='RdYlGn_r', vmin=-abs(J), vmax=abs(J),
        marker='s', s=120, zorder=2
    )
    ax.scatter(
        x, y + 0.5,
        c=links[:, :, 1],
        cmap='RdYlGn_r', vmin=-abs(J), vmax=abs(J),
        marker='s', s=120, zorder=2
    )

    # 3. Plot the sites on top (zorder=2 puts them above the lines)
    ax.scatter(
        x, y,
        c=spins,           # Color by spin value (-1 or +1)
        cmap='coolwarm',     # Blue for -1, Red for +1
        zorder=2,
        vmin=-1, vmax=1
    )

    # Barra dei colori per l'energia dei link e limiti del grafico
    #plt.colorbar(sc, ax=ax, label="Energia Link")
    ax.set_xlim(-0.5, L)
    ax.set_ylim(-0.5, L)
    ax.set_aspect('equal')
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)