from __future__ import annotations

"""Dataset utilities.

This module loads MedMNIST OrganAMNIST and constructs a single tensor dataset.
The fraction of the dataset to use is configurable (default 10% per implementation.md).
"""

from dataclasses import dataclass
import os

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TensorDataset(Dataset):
    images: torch.Tensor  # (N, C, H, W)
    labels: torch.Tensor  # (N,)

    def __len__(self) -> int:  # type: ignore[override]
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):  # type: ignore[override]
        return self.images[idx], self.labels[idx]


def _to_tensor_images(imgs: np.ndarray) -> torch.Tensor:
    """Convert MedMNIST image arrays to normalized float tensors."""
    # MedMNIST provides uint8 images in (N, H, W) for grayscale.
    if imgs.ndim == 3:
        imgs = imgs[:, None, :, :]  # add channel dim
    elif imgs.ndim == 4:
        # already has channels
        pass
    else:
        raise ValueError(f"Unexpected imgs shape: {imgs.shape}")

    x = torch.from_numpy(imgs).to(torch.float32) / 255.0
    return x


def _to_tensor_labels(labels: np.ndarray) -> torch.Tensor:
    """Convert MedMNIST labels to int64 tensor of shape (N,)."""
    # MedMNIST labels are typically (N, 1)
    y = labels
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    return torch.from_numpy(y).to(torch.long)


def load_organamnist_subset(
    *,
    root: str,
    seed: int,
    fraction: float = 0.10,
    download: bool = True,
) -> TensorDataset:
    """Load OrganAMNIST (train+val+test combined) and take a subset.

    We intentionally merge the official splits first, because we later apply the
    per-client 40/30/30 split as part of the FL simulation.
    """

    try:
        from medmnist import OrganAMNIST
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "medmnist is required. Install with `pip install -r requirements.txt`."
        ) from exc

    os.makedirs(root, exist_ok=True)

    # Combine the official splits, then apply our own per-client split.
    splits = []
    for split in ("train", "val", "test"):
        ds = OrganAMNIST(split=split, root=root, download=download)
        splits.append((ds.imgs, ds.labels))

    imgs = np.concatenate([s[0] for s in splits], axis=0)
    labels = np.concatenate([s[1] for s in splits], axis=0)

    x = _to_tensor_images(imgs)
    y = _to_tensor_labels(labels)

    n_total = int(y.shape[0])
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("fraction must be in (0, 1]")

    n_keep = max(1, int(round(n_total * float(fraction))))

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)[:n_keep]

    x = x[perm]
    y = y[perm]

    return TensorDataset(images=x, labels=y)
