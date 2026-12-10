"""Plots and animations of Ising configurations and observables (used by the notebooks and make_gifs.py)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import PolyCollection

from .ising import energy_density


def visualization_configuration(spins, ax):
    """Spins as dots on the lattice grid: white = +1, black = -1. Returns the scatter (for animations)."""
    L = spins.shape[0]
    x, y = np.meshgrid(np.arange(L), np.arange(L))

    # 1. lattice grid lines (bonds)
    ax.set_xticks(np.arange(L))
    ax.set_yticks(np.arange(L))
    ax.grid(True, color='lightgray', linestyle='-', zorder=1)

    # 2. sites on top of the lines
    points = ax.scatter(x, y, c=spins, cmap='gray', vmin=-1, vmax=1, edgecolors='dimgray', zorder=2)

    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(-0.5, L - 0.5)
    ax.set_aspect('equal')
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.invert_yaxis()  # row 0 on top, as when printing the array
    return points


def visualization_energy(spins, J, ax, colorbar=True):
    """Energy of every link, drawn as a rhombus between two sites (green = -J, red = +J).
    Returns the PolyCollection (for animations)."""
    L = spins.shape[0]
    links = energy_density(spins, J)

    # Each link is a rhombus with 60/120 degree angles: the long diagonal (= 1, the lattice spacing)
    # joins a site to its neighbour, the short diagonal is 1/sqrt(3).
    # links[i, j, 0] joins (i, j) to (i, j+1): horizontal; links[i, j, 1] joins (i, j) to (i+1, j): vertical.
    # With periodic boundaries the links of the last row/column stick out of the edge (towards the copy of site 0).
    w = 0.5 / np.sqrt(3)  # half of the short diagonal
    rhombi, energies = [], []
    for i in range(L):
        for j in range(L):
            rhombi.append([(j, i), (j + 0.5, i + w), (j + 1, i), (j + 0.5, i - w)])  # horizontal
            energies.append(links[i, j, 0])
            rhombi.append([(j, i), (j + w, i + 0.5), (j, i + 1), (j - w, i + 0.5)])  # vertical
            energies.append(links[i, j, 1])
    # 2-colour colormap: a continuous one gets re-quantized per frame in GIFs and flickers
    rhombi = PolyCollection(
        rhombi, array=np.array(energies), cmap=plt.get_cmap("RdYlGn_r", 2), clim=(-abs(J), abs(J)), edgecolor="none", zorder=1
    )
    ax.add_collection(rhombi)
    if colorbar:
        ax.figure.colorbar(rhombi, ax=ax, ticks=[-abs(J), abs(J)], label="link energy", shrink=0.8)

    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(-0.5, L + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.invert_yaxis()  # row 0 on top, as when printing the array
    return rhombi


def _save_animation(fig, update, n_frames, gif_file, fps):
    # FuncAnimation calls update(k) for every frame k; Pillow writes the GIF
    ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps)
    ani.save(gif_file, writer="pillow", fps=fps)
    plt.close(fig)  # free memory (and don't show the figure in the notebook)


def save_animation(history, path, J=1.0, every=1, fps=20):
    """One GIF with spins (left) and link energies (right) over time.
    history: array (n_frames, L, L); saves <path>.gif. every: one frame every `every` stored frames."""
    history = history[::every]
    fig, (ax_spin, ax_link) = plt.subplots(1, 2, figsize=(12, 6))
    points = visualization_configuration(history[0], ax_spin)
    rhombi = visualization_energy(history[0], J, ax_link)
    ax_spin.set_title("spins")
    ax_link.set_title("link energy")
    title = fig.suptitle(f"{Path(path).stem}   frame 0")

    def update(k):
        points.set_array(history[k].ravel())  # same order as spins.ravel()
        rhombi.set_array(energy_density(history[k], J).ravel())  # order (i, j, horizontal/vertical)
        title.set_text(f"{Path(path).stem}   frame {k * every}")

    _save_animation(fig, update, len(history), str(Path(path).with_suffix(".gif")), fps)


def plot_observables(t, e, m, c, chi, T, J, axes=None):
    """2x2 grid: energy, magnetization, specific heat, susceptibility vs time (sweeps).
    t, e, m, c, chi: arrays of the same length (c and chi may contain NaN where undefined).
    Returns the figure."""
    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    fig = axes[0, 0].figure
    series = [(e, "energy per site $e$"), (m, "magnetization $m$"),
              (c, "specific heat $c$"), (chi, r"susceptibility $\chi$")]
    for ax, (y, name) in zip(axes.ravel(), series):
        ax.plot(t, y, lw=1)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("time (sweeps)")
    fig.suptitle(rf"T = {T:g}    J = {J:g}    ($T_c \approx 2.269$)")
    fig.tight_layout()
    return fig


def plot_maps_TL(temperatures, sizes, observables, axes=None):
    """Four colour maps: x = temperature, y = L, colour = observable.
    observables: dict {name: array (len(sizes), len(temperatures))}, at most 4 entries.
    NaN cells stay white. Returns the figure."""
    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    fig = axes.ravel()[0].figure
    rows = np.arange(len(sizes))  # L on equally spaced rows (8, 16, 32, 64 are not linear)
    for ax, (name, z) in zip(axes.ravel(), observables.items()):
        # shading="nearest": every cell is centred on its T, even if the T grid is not uniform
        cmap = ax.pcolormesh(temperatures, rows, z, shading="nearest", cmap="viridis")
        ax.figure.colorbar(cmap, ax=ax, label=name)
        ax.axvline(2.269, color="white", ls="--", lw=1)  # Onsager T_c
        ax.set_title(name)
        ax.set_yticks(rows, [str(L) for L in sizes])
    for ax in axes[-1]:
        ax.set_xlabel("temperature T")
    for ax in axes[:, 0]:
        ax.set_ylabel("L")
    fig.suptitle(r"equilibrium observables vs (T, L)    (dashed line: $T_c \approx 2.269$)")
    fig.tight_layout()
    return fig


def plot_surfaces_TL(temperatures, sizes, observables):
    """Four 3D surfaces: x = temperature, y = log2(L), z = observable.
    observables: dict {name: array (len(sizes), len(temperatures))}. Returns the figure."""
    fig = plt.figure(figsize=(13, 10))
    TT, LL = np.meshgrid(temperatures, np.log2(sizes))  # log2(L): 8, 16, 32, 64 equally spaced
    for n, (name, z) in enumerate(observables.items()):
        ax = fig.add_subplot(2, 2, n + 1, projection="3d")
        ax.plot_surface(TT, LL, z, cmap="viridis", edgecolor="k", linewidth=0.3, alpha=0.9)
        ax.set_xlabel("T")
        ax.set_ylabel("L")
        ax.set_yticks(np.log2(sizes), [str(L) for L in sizes])
        ax.set_title(name)
        ax.view_init(elev=25, azim=-60)
    fig.suptitle(r"equilibrium observables vs (T, L)    ($T_c \approx 2.269$)")
    fig.tight_layout()
    return fig
