"""Critical slowing down: integrated autocorrelation time at T ~ T_c vs L, Metropolis vs Wolff.

Intuition: at T_c the correlated domains are as large as the lattice. Metropolis changes them one spin at a
time, so decorrelating takes ~L^z sweeps with z ~ 2 (measured here ~1.4-1.5 on these sizes); Wolff flips
whole domains, so z is close to 0.

Usage (from the repo folder): uv run python -m src.critical_slowing_down
Metropolis: the series already in data/ (simulate.py). Wolff: run here, cached in data/wolff_*.npz.
Times are compared in sweep equivalents: one Wolff step flips <C> spins, i.e. <C>/L^2 sweeps.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .analysis import tau_int
from .ising import energy_density_average, magnetization, wolff_step

T, J = 2.27, 1.0
SIZES = [8, 16, 32, 64]
CUT = 5000          # Metropolis thermalization cut (sweeps), as in notebook 03
WOLFF_STEPS = 20000
WOLFF_CUT = 1000
DATA = Path("data")
rng = np.random.default_rng(1)


def wolff_series(L):
    path = DATA / f"wolff_L{L}_J{J}_T{T}.npz"
    if not path.exists():
        print(f"running Wolff, L = {L}")
        spins = np.ones((L, L), dtype=np.int8)
        e, m, C = [], [], []
        for _ in range(WOLFF_STEPS):
            spins, size = wolff_step(spins, 1 / T, J, rng)
            e.append(energy_density_average(spins, J)); m.append(magnetization(spins)); C.append(size)
        np.savez(path, e=e, m=m, C=C)
    d = np.load(path)
    return d["e"][WOLFF_CUT:], d["m"][WOLFF_CUT:], d["C"][WOLFF_CUT:]


tau = {}  # (algorithm, observable) -> list of tau_int in sweeps, one per L
for L in SIZES:
    d = np.load(DATA / f"ising_L{L}_J{J}_T{T}_min_E_state.npz")
    e, m = d["e"][CUT:], d["m"][CUT:]
    tau.setdefault(("Metropolis", "e"), []).append(tau_int(e))
    tau.setdefault(("Metropolis", "|m|"), []).append(tau_int(np.abs(m)))

    e, m, C = wolff_series(L)
    sweeps_per_step = C.mean() / L**2
    tau.setdefault(("Wolff", "e"), []).append(tau_int(e) * sweeps_per_step)
    tau.setdefault(("Wolff", "|m|"), []).append(tau_int(np.abs(m)) * sweeps_per_step)

fig, ax = plt.subplots(figsize=(6.5, 5))
styles = {"Metropolis": "C0", "Wolff": "C3"}
for (alg, obs), t in tau.items():
    z, logA = np.polyfit(np.log(SIZES), np.log(t), 1)  # tau ~ A L^z
    ax.loglog(SIZES, t, "o-" if obs == "e" else "s--", color=styles[alg],
              label=f"{alg}, {obs}:  z = {z:.2f}")
    print(f"{alg:10s} {obs:4s} tau_int (sweeps) = {np.round(t, 2)}   z = {z:.2f}")
ax.xaxis.set_minor_locator(plt.NullLocator())  # no 2x10^1-style minor labels
ax.set_xticks(SIZES, [str(L) for L in SIZES])
ax.set_xlabel("L")
ax.set_ylabel(r"$\tau_{int}$ (sweeps)")
ax.set_title(rf"Critical slowing down at $T = {T}$ ($\tau \sim L^z$)")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig("figures/critical_slowing_down.png", dpi=150)
