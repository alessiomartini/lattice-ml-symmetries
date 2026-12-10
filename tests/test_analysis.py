"""Exact checks of the histogram reweighting in analysis.py (no Monte Carlo: deterministic and fast)."""

import itertools

import numpy as np

from src.analysis import reweight, thermodynamics

L, J = 4, 1.0
N = L * L


def all_states():
    """Energy and magnetization per site of all 2^16 configurations of the 4x4 periodic lattice."""
    s = np.array(list(itertools.product([-1, 1], repeat=N)), dtype=np.float64).reshape(-1, L, L)
    E = -J * np.sum(s * (np.roll(s, 1, axis=1) + np.roll(s, 1, axis=2)), axis=(1, 2))
    return E / N, s.mean(axis=(1, 2))


def exact_mean_e(e, beta):
    w = np.exp(-beta * N * (e - e.min()))
    return w @ e / w.sum()


def test_reweighting_exact_ensemble():
    # weight every state by its Boltzmann factor at beta0, reweight to other betas: must give the
    # exact Boltzmann averages at those betas (to machine precision)
    e, m = all_states()
    beta0, betas = 0.44, np.array([0.2, 0.3, 0.44, 0.6, 1.0])
    mom = reweight(e, m, N, beta0, betas, log_w0=-beta0 * N * e)
    exact = np.array([exact_mean_e(e, b) for b in betas])
    assert np.allclose(mom["e"], exact, rtol=1e-12, atol=1e-12)


def test_reweighting_identity():
    # at beta = beta0 the weights are uniform: plain averages, ESS = number of samples
    rng = np.random.default_rng(0)
    e, m = rng.normal(-1.5, 0.05, 1000), rng.uniform(-1, 1, 1000)
    mom = reweight(e, m, 1024, 0.44, [0.44])
    assert np.isclose(mom["e"][0], e.mean()) and np.isclose(mom["m2"][0], (m**2).mean())
    assert np.isclose(mom["ess"][0], 1000)


def test_no_overflow_large_lattice():
    # L = 64: E ~ -6000, beta - beta0 = 0.1 gives exponents ~ 600, exp() would overflow without log-sum-exp
    rng = np.random.default_rng(0)
    e = rng.normal(-1.45, 0.01, 5000)
    mom = reweight(e, rng.uniform(-1, 1, 5000), 64 * 64, 0.44, [0.34, 0.54])
    assert np.all(np.isfinite(mom["e"])) and np.all(mom["ess"] >= 1)


def test_binder_cumulant_limits():
    # ordered: m = +-1 exactly -> U4 = 2/3
    mom = {"e": np.zeros(1), "e2": np.zeros(1), "absm": np.ones(1), "m2": np.ones(1), "m4": np.ones(1)}
    assert np.isclose(thermodynamics(mom, [1.0], N)["U4"][0], 2 / 3)
