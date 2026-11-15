"""Training loop shared by the classifier notebooks and scripts."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of configurations whose rounded output equals the label."""
    model.eval()
    with torch.no_grad():
        return (model(X).round() == y).float().mean().item()


def fit(model: nn.Module, train: tuple, val: tuple, epochs: int = 15, batch_size: int = 64,
        lr: float = 1e-3, weight_decay: float = 0.0) -> dict:
    """Train with binary cross-entropy and AdamW; evaluate on the validation set after every epoch.

    Args:
        model: outputs probabilities in [0, 1].
        train, val: (X, y, ...) tuples as returned by ``dataset.load_dataset``.
        weight_decay: AdamW's decoupled L2 pull of the weights towards zero.

    Returns:
        history: lists, one value per epoch, for "train loss", "val loss", "train acc", "val acc".
    """
    (X_train, y_train), (X_val, y_val) = train[:2], val[:2]
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)  # reshuffled every epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCELoss()
    history = {"train loss": [], "val loss": [], "train acc": [], "val acc": []}
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history["train loss"].append(loss_fn(model(X_train), y_train).item())
            history["val loss"].append(loss_fn(model(X_val), y_val).item())
        history["train acc"].append(accuracy(model, X_train, y_train))
        history["val acc"].append(accuracy(model, X_val, y_val))
    return history
