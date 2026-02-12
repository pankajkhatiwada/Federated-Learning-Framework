from __future__ import annotations

"""Federated client logic: local training (+ optional knowledge distillation)."""

import copy
import math
import logging

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .train_utils import accuracy, cycle


LOGGER = logging.getLogger(__name__)


class FederatedClient:
    def __init__(
        self,
        client_id: int,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        cfg: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.client_id = client_id
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.device = device

    def num_train_samples(self) -> int:
        return len(self.train_loader.dataset)

    def _make_optimizer(self, model: nn.Module):
        if self.cfg.optimizer.lower() != "sgd":
            raise ValueError("Only SGD is supported by this implementation")
        return torch.optim.SGD(
            model.parameters(), lr=self.cfg.lr, momentum=self.cfg.momentum
        )

    def _local_train_steps(self, model: nn.Module, steps: int) -> None:
        """Perform a fixed number of SGD update steps over the local train loader."""
        model.train()
        opt = self._make_optimizer(model)
        loss_fn = nn.CrossEntropyLoss()

        it = cycle(self.train_loader)
        for _ in range(int(steps)):
            x, y = next(it)
            x = x.to(self.device)
            y = y.to(self.device)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

    def _distill(self, student: nn.Module, teacher: nn.Module) -> None:
        """Optional knowledge distillation (teacher = global model snapshot).

        Loss = (1-λ)*CE(student, y) + λ*KL(student || teacher), where λ is derived
        from the teacher-student validation accuracy gap.
        """
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        student.train()
        opt = self._make_optimizer(student)
        hard_loss_fn = nn.CrossEntropyLoss()
        kl_loss_fn = nn.KLDivLoss(reduction="batchmean")

        teacher_acc = accuracy(teacher, self.val_loader, self.device)
        student_acc = accuracy(student, self.val_loader, self.device)
        gap = max(0.0, teacher_acc - student_acc)

        lam = float(self.cfg.kd_lambda0) * math.exp(-float(self.cfg.kd_gap_alpha) * gap)
        lam = max(0.0, min(1.0, lam))
        LOGGER.debug(
            "Client %d KD: teacher_acc=%.4f student_acc=%.4f gap=%.4f lambda=%.4f",
            self.client_id,
            teacher_acc,
            student_acc,
            gap,
            lam,
        )
        t = float(self.cfg.kd_temperature)

        for _epoch in range(int(self.cfg.kd_epochs)):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                opt.zero_grad(set_to_none=True)

                student_logits = student(x)
                hard_loss = hard_loss_fn(student_logits, y)

                with torch.no_grad():
                    teacher_logits = teacher(x)

                if t == 1.0:
                    soft_targets = torch.softmax(teacher_logits, dim=1)
                    log_probs = torch.log_softmax(student_logits, dim=1)
                    soft_loss = kl_loss_fn(log_probs, soft_targets)
                else:
                    soft_targets = torch.softmax(teacher_logits / t, dim=1)
                    log_probs = torch.log_softmax(student_logits / t, dim=1)
                    soft_loss = kl_loss_fn(log_probs, soft_targets) * (t * t)

                loss = (1.0 - lam) * hard_loss + lam * soft_loss
                loss.backward()
                opt.step()

    def pretrain(self, global_model: nn.Module) -> dict:
        """Client-side pretraining used before federated rounds (if enabled)."""
        local_model = copy.deepcopy(global_model).to(self.device)
        self._local_train_steps(local_model, self.cfg.pretrain_iterations)
        return {
            "state_dict": {k: v.detach().cpu() for k, v in local_model.state_dict().items()},
            "n": self.num_train_samples(),
        }

    def fit_round(self, global_model: nn.Module) -> dict:
        """Run one federated round locally and return the updated model state."""
        local_model = copy.deepcopy(global_model).to(self.device)

        if self.cfg.use_kd:
            teacher = copy.deepcopy(global_model).to(self.device)
            self._distill(local_model, teacher)

        self._local_train_steps(local_model, self.cfg.local_steps_per_round)

        return {
            "state_dict": {k: v.detach().cpu() for k, v in local_model.state_dict().items()},
            "n": self.num_train_samples(),
        }
