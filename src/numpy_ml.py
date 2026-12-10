"""Machine learning from scratch with numpy only (notebook 10).

No PyTorch here: every gradient is written by hand and checked against finite
differences (`numerical_grad`). The data are the Ising configurations already in
`data/`, so each method can be compared with its PyTorch version (notebooks 04, 07).

Four families (the usual top-level split of ML):
1. supervised: learn p(y | x) from labelled pairs (x, y)       -> logistic regression, MLP
2. unsupervised: structure of p(x) with no labels               -> PCA, k-means
   generative models are mostly unsupervised (density estimation p(x) + sampling) -> RBM
3. self-supervised: labels made from x itself (autoencoder, next-token); here only mentioned
4. reinforcement learning: an agent acts, gets rewards, learns a policy -> tabular Q-learning

STATUS: implemented; every piece is tested in test_numpy_ml.py (gradient checks against finite differences,
planted-structure checks for PCA / k-means, brute-force check for Q-learning).
"""

import numpy as np

# ---------------------------------------------------------------- utilities


def numerical_grad(f, params, eps=1e-6):
    """Central finite differences df/dp for every entry of every array in `params`.

    Used to check hand-written backprop: relative error ~1e-7 or less means correct.
    """
    grads = {}
    for name, p in params.items():
        g = np.zeros_like(p)
        flat, gflat = p.reshape(-1), g.reshape(-1)  # views: editing flat edits p in place
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps
            up = f()
            flat[i] = old - eps
            down = f()
            flat[i] = old
            gflat[i] = (up - down) / (2 * eps)
        grads[name] = g
    return grads


def batches(n, batch_size, rng):
    """Shuffled index batches covering range(n) once (one epoch)."""
    perm = rng.permutation(n)
    return [perm[i : i + batch_size] for i in range(0, n, batch_size)]


# ---------------------------------------------------------------- 1. supervised


def sigmoid(z):
    """σ(z) = 1 / (1 + e^-z), written to avoid overflow for large |z|."""
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))  # always <= 1, never overflows
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def bce_loss(p, y):
    """Binary cross-entropy -mean[y log p + (1-y) log(1-p)]."""
    p = np.clip(p, 1e-12, 1 - 1e-12)  # log(0) guard
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def logistic_regression_grad(w, b, X, y):
    """Loss and gradients of p = σ(X·w + b).  dL/dw = Xᵀ(p - y)/N, dL/db = mean(p - y).

    Expected lesson on Ising: a linear model cannot see the phase from raw spins,
    because s and -s (same phase) give opposite X·w. Accuracy ~ chance unless the
    input is made Z2-invariant (e.g. |m| or s_i s_j).
    """
    y = np.asarray(y).reshape(-1)
    p = sigmoid(X @ w + b)
    return bce_loss(p, y), X.T @ (p - y) / len(y), np.mean(p - y)


def mlp_init(sizes, rng):
    """Weights for a fully connected net, sizes = [n_in, n_hidden, ..., 1] (He init)."""
    params = {}
    for l in range(1, len(sizes)):
        n_in, n_out = sizes[l - 1], sizes[l]
        params[f"W{l}"] = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))  # He: keeps Var(ReLU output) ~ Var(input)
        params[f"b{l}"] = np.zeros(n_out)
    return params


def mlp_forward(params, X):
    """Forward pass with ReLU hidden layers and sigmoid output; returns output and cache."""
    n_layers = len(params) // 2
    cache = [X]  # cache[l] = input of layer l+1 (post-ReLU activation of the previous layer)
    a = X
    for l in range(1, n_layers + 1):
        z = a @ params[f"W{l}"] + params[f"b{l}"]
        a = sigmoid(z) if l == n_layers else np.maximum(z, 0)
        cache.append(a)
    return a, cache


def mlp_backward(params, cache, y):
    """Backpropagation by hand (chain rule layer by layer); returns (loss, grads), grads with the keys of params."""
    n_layers = len(params) // 2
    y = np.asarray(y).reshape(-1, 1)
    p = cache[-1]
    dz = (p - y) / len(y)  # sigmoid + BCE: dL/dz = (p - y)/N (the sigma' cancels the 1/(p(1-p)))
    grads = {}
    for l in range(n_layers, 0, -1):
        grads[f"W{l}"] = cache[l - 1].T @ dz
        grads[f"b{l}"] = dz.sum(axis=0)
        if l > 1:
            dz = (dz @ params[f"W{l}"].T) * (cache[l - 1] > 0)  # back through W, then ReLU' = 1[a > 0]
    return bce_loss(p, y), grads


def sgd_step(params, grads, lr):
    """params <- params - lr * grads (in place)."""
    for k in params:
        params[k] -= lr * grads[k]


# ---------------------------------------------------------------- 2. unsupervised


def pca(X, k):
    """Principal components from the SVD of the centred data: X - mean = U S Vᵀ.

    Returns components (k x n_features), projections and explained variance S²/(N-1).
    Expected: PC1 ∝ magnetization (as in notebook 07).
    """
    mean = X.mean(axis=0)
    Xc = X - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:k]
    return comps, Xc @ comps.T, (S**2 / (len(X) - 1))[:k]


def kmeans(X, k, rng, n_iter=100):
    """Lloyd's algorithm: assign each point to the nearest centre, move centres to the means."""
    N = len(X)
    centres = [X[rng.integers(N)]]
    for _ in range(k - 1):  # k-means++: next centre drawn with probability ~ squared distance to the nearest centre
        d2 = np.min([((X - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(X[rng.choice(N, p=d2 / d2.sum())])
    centres = np.array(centres)
    labels = None
    for _ in range(n_iter):
        d2 = ((X[:, None, :] - centres[None]) ** 2).sum(axis=2)
        new = d2.argmin(axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if np.any(labels == j):  # an empty cluster keeps its old centre
                centres[j] = X[labels == j].mean(axis=0)
    inertia = ((X - centres[labels]) ** 2).sum()
    return centres, labels, inertia


# ---------------------------------------------------------------- 2b. generative


def rbm_init(n_visible, n_hidden, rng):
    """Restricted Boltzmann machine with ±1 visible spins and {0,1} hidden units.

    Energy E(v, h) = -aᵀv - bᵀh - vᵀWh, p(v, h) ∝ e^-E. It is itself an Ising-like model,
    which is why it fits Ising data (Torlai, Melko 2016, cited from memory, to check).
    """
    return {"a": np.zeros(n_visible), "b": np.zeros(n_hidden), "W": rng.normal(0, 0.01, (n_visible, n_hidden))}


def rbm_cd_step(params, v_data, rng, lr, k=1):
    """One step of contrastive divergence CD-k: grad ≈ <v h>_data - <v h>_model(k Gibbs steps).

    Updates params in place (gradient ASCENT on the log-likelihood); returns the reconstruction error.
    """
    a, b, W = params["a"], params["b"], params["W"]
    ph0 = sigmoid(b + v_data @ W)
    h = h0 = (rng.random(ph0.shape) < ph0).astype(float)
    v = v_data
    for _ in range(k):  # k block-Gibbs steps h -> v -> h, starting from the data
        v = np.where(rng.random(v_data.shape) < sigmoid(2 * (a + h @ W.T)), 1.0, -1.0)
        phk = sigmoid(b + v @ W)
        h = (rng.random(phk.shape) < phk).astype(float)
    N = len(v_data)
    # error of the one-step reconstruction E[v | h0] (a monitor only, it is not what CD minimises)
    err = np.mean((v_data - np.tanh(a + h0 @ W.T)) ** 2)
    # positive and negative phase use the probabilities ph0 / phk instead of sampled h (same mean, less noise)
    params["W"] += lr * (v_data.T @ ph0 - v.T @ phk) / N
    params["a"] += lr * (v_data - v).mean(axis=0)
    params["b"] += lr * (ph0 - phk).mean(axis=0)
    return err


def rbm_sample(params, n_samples, n_gibbs, rng, v_init=None):
    """Block Gibbs sampling v -> h -> v of n_samples parallel chains, n_gibbs steps; returns v (n_samples, n_visible).

    Chains start from random spins unless `v_init` is given. Check: histograms of e and m vs Monte Carlo.
    """
    a, b, W = params["a"], params["b"], params["W"]
    v = rng.choice([-1.0, 1.0], size=(n_samples, len(a))) if v_init is None else v_init.copy()
    for _ in range(n_gibbs):
        ph = sigmoid(b + v @ W)
        h = (rng.random(ph.shape) < ph).astype(float)
        v = np.where(rng.random(v.shape) < sigmoid(2 * (a + h @ W.T)), 1.0, -1.0)
    return v


# ---------------------------------------------------------------- 4. reinforcement learning


def ising_env_step(state, action, L=3, J=1.0, step_cost=0.1):
    """Environment: a 3x3 periodic Ising lattice (2^9 = 512 states), action = flip one spin.

    Bit i of the state is spin i (row-major, i = row * L + col), 1 = up. Ground states: 0 and 2^9 - 1.
    Reward = -ΔE - step_cost; the step cost (0.1) makes shorter paths strictly better: without it the
    sum of -ΔE along any path is E_start - E_end, the same for all paths, so every path would tie.
    Episode ends (done) at a ground state. Small enough for a Q table (512 x 9).
    Returns (next_state, reward, done). States are encoded as integers 0..511.
    """
    n = L * L
    spin = lambda s, i: 1 if (s >> i) & 1 else -1  # bit i = 1 -> spin up
    r, c = divmod(action, L)
    nn = [(r, (c + 1) % L), (r, (c - 1) % L), ((r + 1) % L, c), ((r - 1) % L, c)]
    dE = 2 * J * spin(state, action) * sum(spin(state, rr * L + cc) for rr, cc in nn)
    nxt = state ^ (1 << action)
    return nxt, -dE - step_cost, nxt in (0, 2**n - 1)


def q_learning(n_states, n_actions, step, rng, episodes=2000, alpha=0.1, gamma=0.95, eps=0.1, max_steps=50, starts=None, q_init=0.0):
    """Tabular Q-learning: Q(s,a) <- Q + α [r + γ max_a' Q(s',a') - Q], ε-greedy actions.

    Returns (Q, lengths): the table and the number of steps of every training episode.
    Episodes start from a random state in `starts` (default: all) and stop at `done` or after `max_steps`;
    the target at a terminal state is just r (no bootstrap). `step(s, a) -> (s', r, done)`.
    With gamma = 1 the return of a path is E_start - E_end - step_cost * n_steps, so the optimal policy is
    exactly the fewest-flips one; gamma < 1 can prefer a longer path that lowers the energy earlier.
    `q_init` above the true values (here the best return is up to ~24, only a few high-energy states exceed 20) is optimistic initialisation: every untried action looks
    better than the tried ones, so the greedy choice explores by itself (with q_init = 0 and positive returns it does not).
    Check: the greedy policy reaches a ground state from any start in the fewest flips.
    """
    Q = np.full((n_states, n_actions), float(q_init))
    starts = np.arange(n_states) if starts is None else np.asarray(starts)
    lengths = []
    for _ in range(episodes):
        s = rng.choice(starts)
        for t in range(1, max_steps + 1):
            a = rng.integers(n_actions) if rng.random() < eps else int(Q[s].argmax())
            s2, r, done = step(s, a)
            Q[s, a] += alpha * (r + (0 if done else gamma * Q[s2].max()) - Q[s, a])
            s = s2
            if done:
                break
        lengths.append(t)
    return Q, np.array(lengths)


def bfs_min_flips(L=3):
    """Fewest flips from every state to a ground state: breadth-first search backwards from {0, 2^n - 1}.

    A flip is its own inverse, so the graph is undirected and plain BFS from the ground states works.
    Returns an int array of length 2^(L*L).
    """
    n = L * L
    dist = np.full(2**n, -1)
    frontier = [0, 2**n - 1]
    dist[frontier] = 0
    while frontier:
        nxt = []
        for s in frontier:
            for a in range(n):
                t = s ^ (1 << a)
                if dist[t] < 0:
                    dist[t] = dist[s] + 1
                    nxt.append(t)
        frontier = nxt
    return dist


def gridworld_step(state, action, n=5):
    """Smallest RL environment: n x n grid, state = row * n + col, actions 0..3 = up, down, left, right.

    Every move costs -1 (so the best return from a cell is minus the number of steps to the goal),
    a move into a wall leaves the agent where it is, the episode ends in the corner (n-1, n-1).
    Returns (next_state, reward, done), the same contract as `ising_env_step`, so `q_learning` runs on both.
    """
    r, c = divmod(state, n)
    dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][action]
    r, c = min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1)
    return r * n + c, -1.0, (r, c) == (n - 1, n - 1)


def greedy_flips(Q, step, start, max_steps=50):
    """Follow argmax Q from `start`; returns the number of flips to reach a ground state, or None if it does not."""
    s = start
    for t in range(1, max_steps + 1):
        s, _, done = step(s, int(Q[s].argmax()))
        if done:
            return t
    return None


if __name__ == "__main__":
    print("numpy_ml: run `uv run pytest tests/test_numpy_ml.py`; notebook 10 uses it")
