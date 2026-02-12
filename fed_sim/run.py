from __future__ import annotations

"""CLI entry and orchestration for the FedAvg simulation."""

import argparse
import logging
import os
from dataclasses import asdict, replace

import torch
from torch.utils.data import DataLoader, Subset

from .client import FederatedClient
from .config import ExperimentConfig
from .data import load_organamnist_subset
from .model import LeNet5V
from .partition import dirichlet_noniid_partition
from .server import FedAvgServer


LOGGER = logging.getLogger(__name__)


def _pick_device(device: str) -> torch.device:
    """Resolve the requested device string into a torch.device."""
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        return torch.device("cuda")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError("device must be one of: auto, cpu, cuda")


def _split_indices(n: int, train_frac: float, val_frac: float, seed: int):
    """Random per-client split into train/val/test indices.

    For very small client partitions, exact 40/30/30 is not always feasible.
    This function guarantees at least 1 training sample when n > 0.
    """
    if n <= 0:
        return [], [], []

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()

    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))

    # Guarantee at least 1 training sample when possible; exact 40/30/30 is
    # not always feasible for very small n.
    if n_train <= 0:
        n_train = 1
    n_train = min(n_train, n)
    n_val = max(0, min(n_val, n - n_train))
    n_test = n - n_train - n_val

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    assert len(train_idx) + len(val_idx) + len(test_idx) == n
    return train_idx, val_idx, test_idx


def build_clients(cfg: ExperimentConfig, device: torch.device):
    """Load data, partition by Dirichlet non-IID, create client DataLoaders."""
    dataset = load_organamnist_subset(
        root="./data",
        seed=cfg.seed,
        fraction=cfg.data_fraction,
        download=True,
    )

    LOGGER.info(
        "Loaded OrganAMNIST subset: n=%d (fraction=%.2f)",
        len(dataset),
        cfg.data_fraction,
    )

    # Non-IID partition
    partitions = dirichlet_noniid_partition(
        labels=dataset.labels.tolist(),
        num_clients=cfg.num_clients,
        alpha=cfg.dirichlet_alpha,
        seed=cfg.seed,
        min_size=1,
    )

    part_sizes = torch.tensor([len(p) for p in partitions], dtype=torch.int64)
    LOGGER.info(
        "Dirichlet partition done: clients=%d alpha=%.3f sizes(min/mean/max)=%d/%.1f/%d",
        cfg.num_clients,
        cfg.dirichlet_alpha,
        int(part_sizes.min().item()),
        float(part_sizes.float().mean().item()),
        int(part_sizes.max().item()),
    )

    clients: list[FederatedClient] = []
    test_subsets = []

    for client_id, idxs in enumerate(partitions):
        client_ds = Subset(dataset, idxs)
        n = len(client_ds)
        train_idx, val_idx, test_idx = _split_indices(
            n,
            cfg.train_frac,
            cfg.val_frac,
            seed=cfg.seed + client_id,
        )

        train_ds = Subset(client_ds, train_idx)
        val_ds = Subset(client_ds, val_idx)
        test_ds = Subset(client_ds, test_idx)
        test_subsets.append(test_ds)

        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

        clients.append(
            FederatedClient(
                client_id=client_id,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                cfg=cfg,
                device=device,
            )
        )

    # Global test = concatenation of all client tests
    all_test = torch.utils.data.ConcatDataset(test_subsets)
    global_test_loader = DataLoader(all_test, batch_size=cfg.batch_size, shuffle=False)

    return clients, global_test_loader


def run_experiment(cfg: ExperimentConfig):
    """Run a full FedAvg experiment and return per-round metrics."""
    device = _pick_device(cfg.device)
    LOGGER.info(
        "Starting experiment: clients=%d rounds=%d local_steps=%d pretrain_iters=%d batch=%d lr=%.4g device=%s",
        cfg.num_clients,
        cfg.communication_rounds,
        cfg.local_steps_per_round,
        cfg.pretrain_iterations,
        cfg.batch_size,
        cfg.lr,
        str(device),
    )
    clients, global_test_loader = build_clients(cfg, device)

    model = LeNet5V(num_classes=11)
    server = FedAvgServer(
        global_model=model,
        clients=clients,
        global_test_loader=global_test_loader,
        cfg=cfg,
        device=device,
    )

    metrics = server.fit()
    final = metrics[-1]
    return metrics, final


def main(argv: list[str] | None = None) -> int:
    default_cfg = ExperimentConfig()

    p = argparse.ArgumentParser(description="FedAvg simulation on OrganAMNIST (MedMNIST v2)")
    p.add_argument(
        "--num_clients",
        type=int,
        default=default_cfg.num_clients,
        choices=[20, 30, 40, 50],
    )
    p.add_argument("--rounds", type=int, default=default_cfg.communication_rounds)
    p.add_argument("--local_steps", type=int, default=default_cfg.local_steps_per_round)
    p.add_argument("--pretrain_iters", type=int, default=default_cfg.pretrain_iterations)
    p.add_argument(
        "--alpha",
        type=float,
        default=default_cfg.dirichlet_alpha,
        help="Dirichlet alpha",
    )
    p.add_argument("--batch_size", type=int, default=default_cfg.batch_size)
    p.add_argument("--lr", type=float, default=default_cfg.lr)
    p.add_argument(
        "--momentum",
        type=float,
        default=default_cfg.momentum,
        help="SGD momentum",
    )
    p.add_argument("--device", type=str, default=default_cfg.device, choices=["auto", "cpu", "cuda"])

    p.add_argument("--use_kd", action="store_true", default=default_cfg.use_kd)
    p.add_argument("--kd_epochs", type=int, default=default_cfg.kd_epochs)
    p.add_argument("--kd_lambda0", type=float, default=default_cfg.kd_lambda0)
    p.add_argument("--kd_gap_alpha", type=float, default=default_cfg.kd_gap_alpha)

    p.add_argument("--seed", type=int, default=default_cfg.seed)
    p.add_argument("--run_all", action="store_true", help="Run 20/30/40/50 sequentially")

    p.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--log_file", type=str, default="", help="Optional path to write logs")

    args = p.parse_args(argv)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file))

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )

    base_cfg = replace(
        default_cfg,
        num_clients=args.num_clients,
        communication_rounds=args.rounds,
        local_steps_per_round=args.local_steps,
        pretrain_iterations=args.pretrain_iters,
        dirichlet_alpha=args.alpha,
        batch_size=args.batch_size,
        lr=args.lr,
        momentum=args.momentum,
        device=args.device,
        use_kd=args.use_kd,
        kd_epochs=args.kd_epochs,
        kd_lambda0=args.kd_lambda0,
        kd_gap_alpha=args.kd_gap_alpha,
        seed=args.seed,
    )

    LOGGER.info("Effective config: %s", asdict(base_cfg))

    configs = (
        [replace(base_cfg, num_clients=n) for n in (20, 30, 40, 50)]
        if args.run_all
        else [base_cfg]
    )

    for cfg in configs:
        _, final = run_experiment(cfg)
        print(
            f"clients={cfg.num_clients} rounds={cfg.communication_rounds} "
            f"test_acc={final.test_acc:.4f} test_loss={final.test_loss:.4f} device={cfg.device}"
        )

    return 0
