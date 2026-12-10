"""Dataset for the supervised phase classifier: spin configurations from simulate.py, labelled by phase.

    from src.dataset import load_dataset
    d = load_dataset(L=32)
    d["train"], d["val"], d["test"]  ->  each a tuple (X, y, T)

X: (n, L*L) float32 tensor of +-1 (flattened lattice); y: (n, 1) float32, 1 = ordered (T < T_c), 0 = disordered;
T: numpy array with the temperature of every sample (to plot the network output vs T).

Three sets: train (fit the weights), val (choose sizes, epochs, regularization), test (look at it once, at the end).
The split is in Monte Carlo time, not random: consecutive configurations are correlated, so a random split
would put near-copies of training samples in the test set and overstate the accuracy.
"""

from pathlib import Path

import numpy as np
import torch

TC = 2 / np.log(1 + np.sqrt(2))  # Onsager, ~2.269
DATA = Path(__file__).resolve().parent.parent / "data"


def load_dataset(L, cut=5000, fractions=(0.6, 0.2, 0.2), state="min_E_state", J=1.0, seed=0):
    """Configurations of size L at every simulated T, after the thermalization cut.

    - Saved configurations are 20 sweeps apart, so neighbours in time are correlated (tau_int up to
      ~280 sweeps near T_c at L = 64). To keep near-copies out of val/test, the split is in time:
      the first 60% of each run goes to train, the next 20% to val, the last 20% to test.
    - Z2 augmentation: every configuration is added also as -s. The cold start only ever produces
      m > 0, so without it a non-invariant network could learn "sign of m" instead of the phase.
    - The cold start (min_E_state) is used because the hot start at L = 64, T <= 1.5 gets stuck in
      striped states (see notebook 03).
    """
    parts = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    paths = sorted(DATA.glob(f"ising_L{L}_J{J}_T*_{state}.npz"))
    if not paths:
        raise FileNotFoundError(f"no data for L = {L} in {DATA}: run simulate.py first")
    for path in paths:
        T = float(path.name.split("_T")[1].split("_")[0])
        d = np.load(path)
        spins = d["spins"][d["t"] >= cut].reshape(-1, L * L).astype(np.float32)
        n = len(spins)
        edges = np.cumsum([0] + [int(f * n) for f in fractions])
        for name, a, b in zip(parts, edges[:-1], edges[1:]):
            chunk = spins[a:b]
            X, y, Ts = parts[name]
            X += [chunk, -chunk]  # Z2 augmentation
            y += [float(T < TC)] * (2 * len(chunk))
            Ts += [T] * (2 * len(chunk))

    rng = np.random.default_rng(seed)
    out = {}
    for name, (X, y, Ts) in parts.items():
        X, y, Ts = np.concatenate(X), np.array(y, dtype=np.float32), np.array(Ts)
        if name == "train":  # shuffle so that mini-batches mix all temperatures
            perm = rng.permutation(len(X)); X, y, Ts = X[perm], y[perm], Ts[perm]
        out[name] = (torch.from_numpy(X), torch.from_numpy(y).reshape(-1, 1), Ts)
    return out


if __name__ == "__main__":
    d = load_dataset(16)
    for name, (X, y, T) in d.items():
        print(f"{name:5s} X {tuple(X.shape)}  ordered fraction {y.mean().item():.2f}")
        assert set(np.unique(X.numpy())) == {-1.0, 1.0}
        assert abs(X.mean().item()) < 0.05  # Z2 augmentation: total magnetization ~ 0
