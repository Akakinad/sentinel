"""A small neural network (MLP) for the fraud features, for comparison with LightGBM.

Needs the 'compare' dependency group: uv run --group compare ...
Trained on CPU with a fixed seed, so a run is repeatable.
"""

import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

# LightGBM and PyTorch each bundle their own OpenMP. On macOS, PyTorch training with
# several threads in a process that has loaded LightGBM crashes (segmentation fault).
# One PyTorch thread avoids it, and keeps CPU training repeatable.
torch.set_num_threads(1)


class FraudMLP(nn.Module):
    """Numeric inputs plus a category embedding, two hidden layers, one fraud logit."""

    def __init__(
        self,
        n_inputs: int,
        n_categories: int,
        embedding_dim: int = 8,
        hidden: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(n_categories + 1, embedding_dim)  # code 0 = unknown
        layers: list[nn.Module] = []
        size = n_inputs + embedding_dim
        for width in hidden:
            layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        layers.append(nn.Linear(size, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, numeric: torch.Tensor, category: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([numeric, self.embedding(category)], dim=1)
        return self.body(inputs).squeeze(1)


def predict(model: FraudMLP, numeric: np.ndarray, category: np.ndarray) -> np.ndarray:
    """Fraud probabilities, in batches, without tracking gradients."""
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(numeric), 65_536):
            end = start + 65_536
            batch_numeric = torch.from_numpy(np.array(numeric[start:end]))
            batch_category = torch.from_numpy(np.array(category[start:end]))
            scores.append(torch.sigmoid(model(batch_numeric, batch_category)).numpy())
    return np.concatenate(scores)


def train_mlp(
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    validate: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_categories: int,
    *,
    epochs: int = 30,
    batch_size: int = 4096,
    learning_rate: float = 1e-3,
    patience: int = 3,
    seed: int = 42,
    model_options: dict | None = None,
) -> tuple[FraudMLP, list[dict]]:
    """Train with early stopping on validation PR-AUC; return the best model and the history.

    Each split is (numeric inputs, category codes, labels). model_options go to FraudMLP
    (embedding_dim, hidden, dropout).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    numeric, category, labels = (
        torch.from_numpy(np.array(a)) for a in train
    )  # copies: pandas arrays are read-only
    labels = labels.float()
    model = FraudMLP(numeric.shape[1], n_categories, **(model_options or {}))
    positives = float(labels.sum())
    pos_weight = torch.tensor((len(labels) - positives) / max(positives, 1.0))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_score, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(numeric[batch], category[batch]), labels[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        val_score = float(average_precision_score(validate[2], predict(model, *validate[:2])))
        history.append({"epoch": epoch, "train_loss": total / len(labels), "val_pr_auc": val_score})
        if val_score > best_score:
            best_score, best_state, stale = val_score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, history
