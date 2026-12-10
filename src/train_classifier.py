"""
Supervised phase classifier for the 2D Ising model, for several lattice sizes.

Trains a Z2-invariant network (``models.make_classifier``) on raw configurations labelled
ordered (T < T_c) / disordered (T > T_c), then saves:
  figures/classifier_learning.png   train/validation loss and validation accuracy per epoch
  figures/classifier_output.png     mean network output vs T on the test set, one curve per L

Examples
--------
    # the figures of the README (generic MLP, width 12)
    python -m src.train_classifier

    # translation + Z2 invariant network, 4 hidden neurons
    python -m src.train_classifier --width 4 --translation-invariant --tag ti

    # quick smoke test
    python -m src.train_classifier --sizes 8 --epochs 1
"""

import argparse

import matplotlib
import numpy as np
import torch

from .dataset import TC, load_dataset
from .models import make_classifier, n_params
from .training import accuracy, fit


def train_one(L: int, width: int, translation_invariant: bool, epochs: int, seed: int) -> dict:
    """Train on size L; return the history, the test outputs and their temperatures."""
    torch.manual_seed(seed)
    d = load_dataset(L=L)
    model = make_classifier(L, width, translation_invariant)
    history = fit(model, d["train"], d["val"], epochs=epochs, lr=1e-2 if translation_invariant else 1e-3)
    X_test, y_test, T_test = d["test"]
    model.eval()
    with torch.no_grad():
        out = model(X_test).numpy().ravel()
    print(f"L = {L:2d}: {n_params(model)} parameters, val accuracy {history['val acc'][-1]:.3f}, "
          f"test accuracy {accuracy(model, X_test, y_test):.3f}")
    return {"history": history, "out": out, "T": T_test}


def crossing(temps: np.ndarray, mean: np.ndarray) -> float:
    """Temperature where the mean output crosses 0.5 (linear interpolation)."""
    k = int(np.argmax(mean < 0.5))
    return temps[k - 1] + (0.5 - mean[k - 1]) * (temps[k] - temps[k - 1]) / (mean[k] - mean[k - 1])


def plot_learning(results: dict, path: str):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (L, r) in enumerate(results.items()):
        h = r["history"]; ep = np.arange(1, len(h["val acc"]) + 1)
        ax1.semilogy(ep, h["train loss"], "-", color=f"C{i}", label=f"L = {L} train")
        ax1.semilogy(ep, h["val loss"], "--", color=f"C{i}", label=f"L = {L} val")
        ax2.plot(ep, h["val acc"], "o-", ms=3, color=f"C{i}", label=f"L = {L}")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("binary cross-entropy"); ax1.set_title("loss: train (solid) vs validation (dashed)")
    ax1.legend(fontsize=7, ncol=2); ax1.grid(alpha=0.3, which="both")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("validation accuracy"); ax2.set_title("accuracy on the validation set")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150)
    return fig


def plot_output_vs_T(results: dict, path: str):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for i, (L, r) in enumerate(results.items()):
        temps = np.unique(r["T"])
        mean = np.array([r["out"][r["T"] == T].mean() for T in temps])
        err = np.array([r["out"][r["T"] == T].std() for T in temps])
        ax.errorbar(temps, mean, err, fmt="o-", ms=4, capsize=2, color=f"C{i}", label=f"L = {L}")
        print(f"L = {L:2d}: output crosses 0.5 at T = {crossing(temps, mean):.3f}")
    ax.axvline(TC, color="gray", ls="--", label="$T_c$ (Onsager)")
    ax.axhline(0.5, color="gray", lw=0.5)
    ax.set_xlim(1.4, 3.1)
    ax.set_xlabel("T"); ax.set_ylabel("network output (ordered)")
    ax.set_title("Z2-invariant phase classifier"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150)
    return fig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64], help="lattice sizes L")
    parser.add_argument("--width", type=int, default=12, help="hidden width of the MLP")
    parser.add_argument("--translation-invariant", action="store_true", help="the MLP only sees the magnetization")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", type=str, default="", help="suffix for the figure names")
    return parser.parse_args()


if __name__ == "__main__":
    matplotlib.use("Agg")  # save figures without opening windows
    args = parse_args()
    results = {L: train_one(L, args.width, args.translation_invariant, args.epochs, args.seed) for L in args.sizes}
    suffix = f"_{args.tag}" if args.tag else ""
    plot_learning(results, f"figures/classifier_learning{suffix}.png")
    plot_output_vs_T(results, f"figures/classifier_output{suffix}.png")
