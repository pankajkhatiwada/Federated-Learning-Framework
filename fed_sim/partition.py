from __future__ import annotations

"""Client partitioning utilities."""

from collections.abc import Sequence

import numpy as np


def dirichlet_noniid_partition(
    labels: Sequence[int] | np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_size: int = 1,
):
    """Partition sample indices using class-wise Dirichlet distribution.

    For each class c, we sample a probability vector p ~ Dir(alpha) over clients,
    then split the indices of class c according to p. Concatenating across
    classes yields label-skewed (non-IID) client datasets.

    Returns a list of index lists of length `num_clients`.
    """

    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    classes = np.unique(labels_arr)

    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")

    # Some Dirichlet draws can produce empty clients (especially for small alpha).
    # We retry until each client has at least `min_size` samples.
    while True:
        client_indices = [[] for _ in range(num_clients)]

        for cls in classes:
            cls_idx = np.where(labels_arr == cls)[0]
            rng.shuffle(cls_idx)

            proportions = rng.dirichlet(np.full(num_clients, alpha))
            # convert proportions into split points
            split_points = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
            cls_splits = np.split(cls_idx, split_points)

            for client_id, split in enumerate(cls_splits):
                if split.size:
                    client_indices[client_id].extend(split.tolist())

        sizes = np.array([len(x) for x in client_indices])
        if sizes.min() >= min_size:
            break

        # try again with a different RNG stream
        seed += 1
        rng = np.random.default_rng(seed)

    for idxs in client_indices:
        rng.shuffle(idxs)

    return client_indices
