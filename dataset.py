# Dataset for the supervised phase classifier: spin configurations from simulate.py, labelled by phase.
#
#   from dataset import load_dataset
#   X_train, y_train, X_test, y_test, T_test = load_dataset(L=32)
#
# X: (n, L*L) float32 tensors of +-1 (flattened lattice); y: (n, 1) float32, 1 = ordered (T < T_c), 0 = disordered.
# T_test: temperature of every test sample, to plot the network output vs T.

from pathlib import Path

import numpy as np
import torch

TC = 2 / np.log(1 + np.sqrt(2))  # Onsager, ~2.269
DATA = Path(__file__).resolve().parent / "data"


def load_dataset(L, cut=5000, train_fraction=0.7, state="min_E_state", J=1.0, seed=0):
    """Configurations of size L at every simulated T, after the thermalization cut.

    - Saved configurations are 20 sweeps apart, so neighbours in time are correlated (tau_int up to
      ~280 sweeps near T_c at L = 64). To keep correlated copies out of the test set, the split is in
      time: the first `train_fraction` of each run goes to training, the rest to testing.
    - Z2 augmentation: every configuration is added also as -s. The cold start only ever produces
      m > 0, so without it the network could learn "sign of m" instead of "ordered vs disordered".
    - The cold start (min_E_state) is used because the hot start at L = 64, T <= 1.5 gets stuck in
      striped states (see notebook 03).
    """
    X_train, y_train, X_test, y_test, T_test = [], [], [], [], []
    for path in sorted(DATA.glob(f"ising_L{L}_J{J}_T*_{state}.npz")):
        T = float(path.name.split("_T")[1].split("_")[0])
        d = np.load(path)
        spins = d["spins"][d["t"] >= cut].reshape(-1, L * L).astype(np.float32)
        spins = np.concatenate([spins, -spins])  # Z2 augmentation (as two halves, so the time split still works)
        half = len(spins) // 2
        n_train = int(train_fraction * half)
        label = float(T < TC)
        for part in (spins[:half], spins[half:]):  # original and flipped copies, each split in time
            X_train.append(part[:n_train]); X_test.append(part[n_train:])
            y_train += [label] * n_train; y_test += [label] * (half - n_train)
            T_test += [T] * (half - n_train)

    if not X_train:
        raise FileNotFoundError(f"no data for L = {L} in {DATA}: run simulate.py first")
    X_train, X_test = np.concatenate(X_train), np.concatenate(X_test)
    perm = np.random.default_rng(seed).permutation(len(X_train))  # shuffle training set (mini-batches mix all T)
    to_tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return (to_tensor(X_train[perm]), to_tensor(y_train)[perm].reshape(-1, 1),
            to_tensor(X_test), to_tensor(y_test).reshape(-1, 1), np.array(T_test))


if __name__ == "__main__":
    X_train, y_train, X_test, y_test, T_test = load_dataset(16)
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape, T_test.shape)
    assert set(np.unique(X_train.numpy())) == {-1.0, 1.0}
    assert abs(X_train.mean().item()) < 0.05  # Z2 augmentation: total magnetization ~ 0
    print("ordered fraction (train):", y_train.mean().item())
