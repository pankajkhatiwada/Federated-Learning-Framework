from __future__ import annotations

"""Federated server logic for FedAvg aggregation."""

from dataclasses import dataclass
import logging

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .client import FederatedClient
from .config import ExperimentConfig
from .train_utils import evaluate


LOGGER = logging.getLogger(__name__)


@dataclass
class RoundMetrics:
    round_idx: int
    test_loss: float
    test_acc: float


class FedAvgServer:
    def __init__(
        self,
        global_model: nn.Module,
        clients: list[FederatedClient],
        global_test_loader: DataLoader,
        cfg: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.global_model = global_model.to(device)
        self.clients = clients
        self.global_test_loader = global_test_loader
        self.cfg = cfg
        self.device = device

    def _aggregate(self, client_updates: list[dict]) -> None:
        """Aggregate client model states into the global model using FedAvg.

        Floating-point tensors are weighted-averaged by client sample count.
        Integer buffers (e.g., BatchNorm `num_batches_tracked`) are copied from
        a representative client (they are not meaningful to average).
        """
        total_n = sum(int(u["n"]) for u in client_updates)
        if total_n <= 0:
            raise RuntimeError("No client samples available for aggregation")

        first_state = client_updates[0]["state_dict"]
        global_state = {}
        for k, v in first_state.items():
            if torch.is_floating_point(v) or torch.is_complex(v):
                global_state[k] = torch.zeros_like(v)
            else:
                global_state[k] = v.clone()

        for upd in client_updates:
            n_k = int(upd["n"])
            weight = n_k / total_n
            for k, v in upd["state_dict"].items():
                if torch.is_floating_point(v) or torch.is_complex(v):
                    global_state[k] += v * weight
                else:
                    # Non-floating buffers (e.g., BatchNorm num_batches_tracked)
                    # are not meaningfully averaged.
                    continue

        self.global_model.load_state_dict(global_state, strict=True)

    def pretrain(self) -> None:
        """Optional pretraining phase (local training then one aggregation)."""
        if self.cfg.pretrain_iterations <= 0:
            return
        LOGGER.info("Pretraining: iters=%d (one-shot aggregation)", self.cfg.pretrain_iterations)
        updates = [c.pretrain(self.global_model) for c in self.clients]
        self._aggregate(updates)
        LOGGER.info("Pretraining complete")

    def fit(self) -> list[RoundMetrics]:
        """Run federated rounds and return global test metrics per round."""
        self.pretrain()

        metrics: list[RoundMetrics] = []
        for r in tqdm(range(1, int(self.cfg.communication_rounds) + 1), desc="FedAvg rounds"):
            updates = [c.fit_round(self.global_model) for c in self.clients]
            self._aggregate(updates)

            m = evaluate(self.global_model, self.global_test_loader, self.device)
            metrics.append(RoundMetrics(round_idx=r, test_loss=float(m["loss"]), test_acc=float(m["acc"])))
            LOGGER.info("Round %d/%d | test_loss=%.4f test_acc=%.4f", r, self.cfg.communication_rounds, metrics[-1].test_loss, metrics[-1].test_acc)

        return metrics
