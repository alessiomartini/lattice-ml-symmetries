"""
Phase classifiers for 2D Ising configurations, with symmetries built in.

Input: a batch of flattened configurations x of shape (batch, L*L), entries +-1.
Output: probability that each configuration is in the ordered phase.

Symmetries of the problem (the phase of a configuration does not change under them):

  * Z2 (global spin flip)   s -> -s
        ``Z2Invariant`` symmetrizes any network g:  f(s) = sigmoid((g(s) + g(-s)) / 2).
        A linear g is odd up to its bias, so the symmetrized output is a constant:
        a Z2-invariant classifier needs a nonlinearity.

  * Translations on the torus   s_{i,j} -> s_{i+a, j+b}
        ``TranslationInvariant`` averages over the lattice before anything else, so the
        network only sees the magnetization m (global average pooling with tied weights).

``make_classifier`` builds both variants with the same small MLP, so that the symmetry
is the only difference (ablation by a flag). Invariance is checked in ``test_models.py``.
"""

import torch
from torch import nn


def mlp(in_features: int, width: int, dropout: float = 0.0) -> nn.Module:
    """in_features -> width -> 1 (one hidden ReLU layer); width = 0 gives a linear map."""
    if width == 0:
        return nn.Linear(in_features, 1)
    return nn.Sequential(nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 1))


class Z2Invariant(nn.Module):
    """f(s) = sigmoid((g(s) + g(-s)) / 2): invariant under s -> -s whatever g learns."""

    def __init__(self, g: nn.Module):
        super().__init__()
        self.g = g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((self.g(x) + self.g(-x)) / 2)


class TranslationInvariant(nn.Module):
    """Applies ``net`` to the magnetization m = mean of the spins: all sites share one weight."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.mean(1, keepdim=True))


def make_classifier(L: int, width: int, translation_invariant: bool = False, dropout: float = 0.0) -> nn.Module:
    """Z2-invariant classifier for L x L configurations.

    Args:
        L: linear lattice size (input has L*L features).
        width: hidden width of the MLP (0 = no hidden layer).
        translation_invariant: if True the MLP only sees m (1 input feature) instead of all L*L spins.
        dropout: dropout probability after the hidden layer.
    """
    if translation_invariant:
        return Z2Invariant(TranslationInvariant(mlp(1, width, dropout)))
    return Z2Invariant(mlp(L * L, width, dropout))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
