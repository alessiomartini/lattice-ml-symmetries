"""Symmetry checks for the classifiers in models.py: the output must not change under the symmetries of the problem."""

import numpy as np
import pytest
import torch

from src.models import make_classifier

L = 8


def random_configs(n: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (n, L * L), generator=g).float() * 2 - 1


def roll(x: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """Translate every configuration by (a, b) on the torus."""
    return torch.roll(x.reshape(-1, L, L), shifts=(a, b), dims=(1, 2)).reshape(-1, L * L)


@pytest.mark.parametrize("translation_invariant", [False, True])
@pytest.mark.parametrize("width", [0, 1, 12])
def test_z2_invariance(width, translation_invariant):
    torch.manual_seed(0)
    model = make_classifier(L, width, translation_invariant).eval()
    x = random_configs()
    with torch.no_grad():
        assert torch.allclose(model(x), model(-x), atol=1e-6)


def test_linear_z2_classifier_is_constant():
    # without a hidden layer the symmetrized output is sigmoid(bias): the same for every input
    torch.manual_seed(0)
    model = make_classifier(L, width=0).eval()
    with torch.no_grad():
        out = model(random_configs())
    assert torch.allclose(out, out[0].expand_as(out))


def test_translation_invariance():
    torch.manual_seed(0)
    model = make_classifier(L, width=4, translation_invariant=True).eval()
    x = random_configs()
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for _ in range(5):
            a, b = (int(v) for v in rng.integers(0, L, size=2))
            assert torch.allclose(model(x), model(roll(x, a, b)), atol=1e-6)


def test_generic_classifier_is_not_translation_invariant():
    # the baseline has one weight per site: translating the input changes its output
    torch.manual_seed(0)
    model = make_classifier(L, width=12).eval()
    x = random_configs()
    with torch.no_grad():
        assert not torch.allclose(model(x), model(roll(x, 1, 0)), atol=1e-6)
