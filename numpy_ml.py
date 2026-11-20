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

STATUS: structure only. Every function raises NotImplementedError until implemented;
each one gets a test in test_numpy_ml.py when it is written.
"""

import numpy as np

# ---------------------------------------------------------------- utilities


def numerical_grad(f, params, eps=1e-6):
    """Central finite differences df/dp for every entry of every array in `params`.

    Used to check hand-written backprop: relative error ~1e-7 or less means correct.
    """
    raise NotImplementedError


def batches(n, batch_size, rng):
    """Shuffled index batches covering range(n) once (one epoch)."""
    raise NotImplementedError


# ---------------------------------------------------------------- 1. supervised


def sigmoid(z):
    """σ(z) = 1 / (1 + e^-z), written to avoid overflow for large |z|."""
    raise NotImplementedError


def bce_loss(p, y):
    """Binary cross-entropy -mean[y log p + (1-y) log(1-p)]."""
    raise NotImplementedError


def logistic_regression_grad(w, b, X, y):
    """Loss and gradients of p = σ(X·w + b).  dL/dw = Xᵀ(p - y)/N, dL/db = mean(p - y).

    Expected lesson on Ising: a linear model cannot see the phase from raw spins,
    because s and -s (same phase) give opposite X·w. Accuracy ~ chance unless the
    input is made Z2-invariant (e.g. |m| or s_i s_j).
    """
    raise NotImplementedError


def mlp_init(sizes, rng):
    """Weights for a fully connected net, sizes = [n_in, n_hidden, ..., 1] (He init)."""
    raise NotImplementedError


def mlp_forward(params, X):
    """Forward pass with ReLU hidden layers and sigmoid output; returns output and cache."""
    raise NotImplementedError


def mlp_backward(params, cache, y):
    """Backpropagation by hand (chain rule layer by layer); returns gradients like params."""
    raise NotImplementedError


def sgd_step(params, grads, lr):
    """params <- params - lr * grads (in place)."""
    raise NotImplementedError


# ---------------------------------------------------------------- 2. unsupervised


def pca(X, k):
    """Principal components from the SVD of the centred data: X - mean = U S Vᵀ.

    Returns components (k x n_features), projections and explained variance S²/(N-1).
    Expected: PC1 ∝ magnetization (as in notebook 07).
    """
    raise NotImplementedError


def kmeans(X, k, rng, n_iter=100):
    """Lloyd's algorithm: assign each point to the nearest centre, move centres to the means."""
    raise NotImplementedError


# ---------------------------------------------------------------- 2b. generative


def rbm_init(n_visible, n_hidden, rng):
    """Restricted Boltzmann machine with ±1 visible spins and {0,1} hidden units.

    Energy E(v, h) = -aᵀv - bᵀh - vᵀWh, p(v, h) ∝ e^-E. It is itself an Ising-like model,
    which is why it fits Ising data (Torlai, Melko 2016, cited from memory, to check).
    """
    raise NotImplementedError


def rbm_cd_step(params, v_data, rng, lr, k=1):
    """One step of contrastive divergence CD-k: grad ≈ <v h>_data - <v h>_model(k Gibbs steps)."""
    raise NotImplementedError


def rbm_sample(params, n_samples, n_gibbs, rng):
    """Block Gibbs sampling v -> h -> v. Check: histograms of e and m vs Monte Carlo."""
    raise NotImplementedError


# ---------------------------------------------------------------- 4. reinforcement learning


def ising_env_step(state, action, L=3, J=1.0):
    """Environment: a 3x3 periodic Ising lattice (2^9 = 512 states), action = flip one spin.

    Reward = -ΔE, episode ends at a ground state. Small enough for a Q table (512 x 9).
    Returns (next_state, reward, done). States are encoded as integers 0..511.
    """
    raise NotImplementedError


def q_learning(n_states, n_actions, step, rng, episodes=2000, alpha=0.1, gamma=0.95, eps=0.1):
    """Tabular Q-learning: Q(s,a) <- Q + α [r + γ max_a' Q(s',a') - Q], ε-greedy actions.

    Check: the greedy policy reaches a ground state from any start in the fewest flips.
    """
    raise NotImplementedError


if __name__ == "__main__":
    np.random.default_rng(0)
    print("numpy_ml: structure only, see the docstrings")
