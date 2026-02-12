from __future__ import annotations

"""Training/evaluation helper utilities."""

import math
from collections.abc import Iterable

import torch
from torch import nn


@torch.no_grad()
def accuracy(model: nn.Module, loader: Iterable, device: torch.device) -> float:
    """Compute accuracy over a DataLoader-like iterable."""
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return (correct / total) if total else 0.0


@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable, device: torch.device) -> dict:
    """Compute average cross-entropy loss and accuracy over a loader."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    total_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        batch_size = int(y.numel())
        total_loss += float(loss.item()) * batch_size
        total += batch_size
        correct += int((logits.argmax(dim=1) == y).sum().item())

    if total == 0:
        return {"loss": math.nan, "acc": 0.0, "n": 0}

    return {"loss": total_loss / total, "acc": correct / total, "n": total}


def cycle(loader: Iterable):
    """Infinite generator cycling over a loader (used for fixed-step training)."""
    while True:
        for batch in loader:
            yield batch
