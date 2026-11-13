from pathlib import Path

import numpy as np
from matplotlib.collections import PolyCollection
import matplotlib.animation as animation
import matplotlib.pyplot as plt

from ising import energy_density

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
    punti = ax.scatter(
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
    return punti  # serve all'animazione per cambiare i colori

def visualization_energy(spins, J, ax, colorbar=True):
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
        rombi, array=np.array(energie), cmap=plt.get_cmap("RdYlGn_r", 2), clim=(-abs(J), abs(J)), edgecolor="none", zorder=1
    )
    ax.add_collection(rombi)
    if colorbar:
        ax.figure.colorbar(rombi, ax=ax, ticks=[-abs(J), abs(J)], label="energia del link", shrink=0.8)

    # 2. Siti sopra i rombi: bianco = +1, nero = -1 (colori diversi da quelli dei link)
    #ax.scatter(x, y, c=spins, cmap="gray", vmin=-1, vmax=1, edgecolors="dimgray", s=60, zorder=2)

    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(-0.5, L + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.invert_yaxis()  # riga 0 in alto, come quando si stampa l'array
    return rombi  # serve all'animazione per cambiare i colori

def _salva_animazione(fig, aggiorna, n_frames, file_gif, fps):
    # FuncAnimation chiama aggiorna(k) per ogni frame k e salva la sequenza come GIF (con Pillow)
    ani = animation.FuncAnimation(fig, aggiorna, frames=n_frames, interval=1000 / fps)
    ani.save(file_gif, writer="pillow", fps=fps)
    plt.close(fig)  # libera la memoria (e non mostra la figura nel notebook)


def save_animation(storia, percorso_file, J=1.0, ogni=1, fps=20):
    """Una GIF con spin (sinistra) ed energia dei link (destra) nel tempo.
    storia: array (n_steps, L, L); salva <percorso_file senza .npy>.gif. ogni: un frame ogni `ogni` step."""
    storia = storia[::ogni]
    fig, (ax_spin, ax_link) = plt.subplots(1, 2, figsize=(12, 6))
    punti = visualization_configuration(storia[0], ax_spin)
    rombi = visualization_energy(storia[0], J, ax_link)
    ax_spin.set_title("spin")
    ax_link.set_title("energia dei link")
    titolo = fig.suptitle(f"{Path(percorso_file).stem}   step 0")

    def aggiorna(k):
        punti.set_array(storia[k].ravel())  # stesso ordine di spins.ravel()
        rombi.set_array(energy_density(storia[k], J).ravel())  # ordine (i, j, orizzontale/verticale)
        titolo.set_text(f"{Path(percorso_file).stem}   step {k * ogni}")

    _salva_animazione(fig, aggiorna, len(storia), str(Path(percorso_file).with_suffix(".gif")), fps)


def plot_osservabili(t, e, m, c, chi, T, J, axes=None):
    """Griglia 2x2: energia, magnetizzazione, calore specifico, suscettibilita' vs tempo (sweep).
    t, e, m, c, chi: array della stessa lunghezza (c e chi possono contenere NaN dove non definiti).
    Ritorna la figura."""
    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    fig = axes[0, 0].figure
    serie = [(e, "energia per sito $e$"), (m, "magnetizzazione $m$"),
             (c, "calore specifico $c$"), (chi, r"suscettibilita' $\chi$")]
    for ax, (y, nome) in zip(axes.ravel(), serie):
        ax.plot(t, y, lw=1)
        ax.set_ylabel(nome)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("tempo (sweep)")
    fig.suptitle(rf"T = {T:g}    J = {J:g}    ($T_c \approx 2.269$)")
    fig.tight_layout()
    return fig


def plot_mappe_TL(temperature, lati, osservabili, axes=None):
    """Quattro mappe di colore: asse x = temperatura, asse y = L, colore = osservabile.
    osservabili: dict {nome: array (len(lati), len(temperature))}, al massimo 4 voci.
    Le celle NaN restano bianche. Ritorna la figura."""
    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    fig = axes.ravel()[0].figure
    righe = np.arange(len(lati))  # L su righe equispaziate (8, 16, 32, 64 non sono lineari)
    for ax, (nome, z) in zip(axes.ravel(), osservabili.items()):
        # shading="nearest": ogni cella e' centrata sul suo T, anche se le T non sono equispaziate
        mappa = ax.pcolormesh(temperature, righe, z, shading="nearest", cmap="viridis")
        ax.figure.colorbar(mappa, ax=ax, label=nome)
        ax.axvline(2.269, color="white", ls="--", lw=1)  # T_c di Onsager
        ax.set_title(nome)
        ax.set_yticks(righe, [str(L) for L in lati])
    for ax in axes[-1]:
        ax.set_xlabel("temperatura T")
    for ax in axes[:, 0]:
        ax.set_ylabel("L")
    fig.suptitle(r"osservabili all'equilibrio vs (T, L)    (linea tratteggiata: $T_c \approx 2.269$)")
    fig.tight_layout()
    return fig


def plot_superfici_TL(temperature, lati, osservabili):
    """Quattro superfici 3D: x = temperatura, y = log2(L), z = osservabile.
    osservabili: dict {nome: array (len(lati), len(temperature))}. Ritorna la figura."""
    fig = plt.figure(figsize=(13, 10))
    TT, LL = np.meshgrid(temperature, np.log2(lati))  # log2(L): 8, 16, 32, 64 equispaziati
    for n, (nome, z) in enumerate(osservabili.items()):
        ax = fig.add_subplot(2, 2, n + 1, projection="3d")
        ax.plot_surface(TT, LL, z, cmap="viridis", edgecolor="k", linewidth=0.3, alpha=0.9)
        ax.set_xlabel("T")
        ax.set_ylabel("L")
        ax.set_yticks(np.log2(lati), [str(L) for L in lati])
        ax.set_title(nome)
        ax.view_init(elev=25, azim=-60)
    fig.suptitle(r"osservabili all'equilibrio vs (T, L)    ($T_c \approx 2.269$)")
    fig.tight_layout()
    return fig
