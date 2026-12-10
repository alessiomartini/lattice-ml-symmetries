import numpy as np

from src import numpy_ml as ml


def rel_err(a, b):
    return np.abs(a - b).max() / (np.abs(a).max() + np.abs(b).max() + 1e-12)


def test_logistic_gradient():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 5)), rng.integers(0, 2, 20).astype(float)
    params = {"w": rng.normal(size=5), "b": np.array([0.3])}
    loss = lambda: ml.logistic_regression_grad(params["w"], params["b"][0], X, y)[0]
    _, dw, db = ml.logistic_regression_grad(params["w"], params["b"][0], X, y)
    num = ml.numerical_grad(loss, params)
    assert rel_err(dw, num["w"]) < 1e-5 and rel_err(db, num["b"][0]) < 1e-5


def test_mlp_gradient():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(16, 6)), rng.integers(0, 2, (16, 1)).astype(float)
    params = ml.mlp_init([6, 8, 5, 1], rng)
    for k in params:  # nonzero biases, otherwise the check is weaker
        if k.startswith("b"):
            params[k] += rng.normal(size=params[k].shape)
    _, grads = ml.mlp_backward(params, ml.mlp_forward(params, X)[1], y)
    num = ml.numerical_grad(lambda: ml.bce_loss(ml.mlp_forward(params, X)[0], y), params)
    assert all(rel_err(grads[k], num[k]) < 1e-5 for k in params)


def test_sigmoid_no_overflow():
    s = ml.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(s, [0, 0.5, 1])


def test_batches_cover_once():
    b = ml.batches(10, 3, np.random.default_rng(0))
    assert sorted(np.concatenate(b)) == list(range(10))


def test_pca_planted_direction():
    rng = np.random.default_rng(2)
    u = np.array([3, 4, 0, 0]) / 5
    X = rng.normal(size=(500, 1)) * 5 * u + rng.normal(size=(500, 4)) * 0.1 + 7
    comps, proj, var = ml.pca(X, 2)
    assert abs(comps[0] @ u) > 0.999 and var[0] > 100 * var[1] and proj.shape == (500, 2)


def test_kmeans_three_blobs():
    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    X = np.concatenate([c + rng.normal(size=(50, 2)) for c in centres])
    _, labels, _ = ml.kmeans(X, 3, rng)
    assert all(len(set(labels[i * 50 : (i + 1) * 50])) == 1 for i in range(3)) and len(set(labels)) == 3


def test_rbm_shapes_values_and_learning():
    rng = np.random.default_rng(4)
    # data: 8 spins, all equal (a ferromagnet); a few CD steps must reduce the reconstruction error
    data = np.repeat(rng.choice([-1.0, 1.0], size=(200, 1)), 8, axis=1)
    p = ml.rbm_init(8, 4, rng)
    errs = [ml.rbm_cd_step(p, data, rng, lr=0.1) for _ in range(200)]
    assert errs[-1] < errs[0]
    v = ml.rbm_sample(p, 30, 20, rng)
    assert v.shape == (30, 8) and set(np.unique(v)) <= {-1.0, 1.0}
    assert np.mean(np.abs(v.mean(axis=1))) > 0.8  # samples are (mostly) aligned like the data


def test_ising_env_energy_changes():
    # all up: flipping one spin breaks 4 bonds: dE = +8
    nxt, r, done = ml.ising_env_step(511, 4, step_cost=0.0)
    assert nxt == 511 ^ (1 << 4) and r == -8 and not done
    # one spin down in all-up, flip it back: dE = -8 and we reach the ground state
    nxt, r, done = ml.ising_env_step(511 ^ (1 << 4), 4, step_cost=0.0)
    assert nxt == 511 and r == 8 and done
    # checkerboard-like: spin 0 up with neighbours 1, 2, 3, 6 (right, left, down, up) -> on the 3x3 torus
    # make all neighbours down: dE = 2 * (+1) * (-4) = -8
    s = 1  # only spin 0 up
    assert ml.ising_env_step(s, 0, step_cost=0.0)[1] == 8


def test_bfs_min_flips():
    d = ml.bfs_min_flips()
    assert d[0] == d[511] == 0 and d[1] == 1 and d.min() == 0 and (d >= 0).all()
    assert d.max() <= 4  # at most 4 flips (the minority has <= 4 spins)


def test_q_learning_reaches_ground_state_from_every_start():
    rng = np.random.default_rng(5)
    step = ml.ising_env_step
    starts = np.arange(1, 511)
    Q, _ = ml.q_learning(512, 9, step, rng, episodes=15000, alpha=1.0, gamma=1.0, eps=0.1, starts=starts, q_init=20)
    d = ml.bfs_min_flips()
    got = [ml.greedy_flips(Q, step, s) for s in starts]
    assert all(g is not None for g in got)
    assert np.mean([g == d[s] for g, s in zip(got, starts)]) > 0.95


def test_gridworld_q_learning_finds_shortest_path():
    n = 5
    step = lambda s, a: ml.gridworld_step(s, a, n)
    Q, _ = ml.q_learning(n * n, 4, step, np.random.default_rng(0), episodes=2000, alpha=0.5, gamma=1.0, eps=0.2, starts=np.arange(n * n - 1))
    for s in range(n * n - 1):
        r, c = divmod(s, n)
        assert ml.greedy_flips(Q, step, s) == (n - 1 - r) + (n - 1 - c)  # Manhattan distance to the corner
