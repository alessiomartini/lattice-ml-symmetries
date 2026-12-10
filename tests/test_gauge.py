# Tests of gauge.py: exact values on known configurations, local vs global action, gauge invariance.
import numpy as np

from src.gauge import (
    center_transform,
    delta_action,
    init_links,
    metropolis_sweep,
    plaquette_average,
    polyakov_loop,
    random_gauge_transform,
    wilson_loop,
)

L = 4


def total_action(links, beta):
    # S = -beta * sum_p U_p, with 3 L^3 plaquettes
    return -beta * plaquette_average(links) * 3 * links.shape[1] ** 3


def test_cold():
    # all links +1: every loop is +1
    links = init_links(L)
    assert plaquette_average(links) == 1.0
    assert wilson_loop(links, 2, 3) == 1.0


def test_one_flipped_link():
    # a flipped link belongs to 4 plaquettes: <U_p> = 1 - 2 * 4 / (3 L^3)
    links = init_links(L)
    links[1, 2, 0, 3] = -1
    assert np.isclose(plaquette_average(links), 1 - 8 / (3 * L**3))


def test_delta_action_matches_global():
    # dS from the 4 local plaquettes equals the difference of the total action, for every link
    rng = np.random.default_rng(0)
    links = init_links(L, cold=False, rng=rng)
    beta = 0.7
    for mu in range(3):
        for x, y, z in [(0, 0, 0), (3, 1, 2), (1, 3, 3)]:
            before = total_action(links, beta)
            dS = delta_action(links, beta, mu, x, y, z)
            links[mu, x, y, z] *= -1
            assert np.isclose(total_action(links, beta) - before, dS)


def test_gauge_invariance():
    # plaquette and Wilson loops are exactly unchanged; single links are not
    rng = np.random.default_rng(1)
    links = init_links(L, cold=False, rng=rng)
    g = random_gauge_transform(links, rng)
    assert not np.array_equal(g, links)
    assert plaquette_average(g) == plaquette_average(links)
    for R, T in [(1, 2), (2, 2), (2, 3)]:
        assert wilson_loop(g, R, T) == wilson_loop(links, R, T)


def test_strong_coupling():
    # small beta: <U_p> = tanh(beta) + O(tanh^5 beta)
    rng = np.random.default_rng(2)
    links = init_links(L, cold=False, rng=rng)
    beta = 0.3
    for _ in range(100):
        metropolis_sweep(links, beta, rng)
    p = [plaquette_average(metropolis_sweep(links, beta, rng)) for _ in range(1000)]
    assert abs(np.mean(p) - np.tanh(beta)) < 0.01


def test_center_symmetry():
    # 1-form symmetry: action and contractible loops unchanged, Polyakov loops flip sign,
    # and a gauge transformation cannot do that (it leaves P unchanged)
    rng = np.random.default_rng(3)
    links = init_links(L, cold=False, rng=rng)
    for mu in range(3):
        c = center_transform(links, mu=mu, x0=1)
        assert plaquette_average(c) == plaquette_average(links)
        for R, T in [(1, 2), (2, 2), (2, 3)]:
            assert wilson_loop(c, R, T) == wilson_loop(links, R, T)
        assert polyakov_loop(c, mu) == -polyakov_loop(links, mu)
        assert polyakov_loop(random_gauge_transform(links, rng), mu) == polyakov_loop(links, mu)
    # cold start: every Polyakov loop is +1; one centre flip makes it -1
    assert polyakov_loop(center_transform(init_links(L))) == -1.0
