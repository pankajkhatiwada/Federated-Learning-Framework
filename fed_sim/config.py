from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "organamnist"
    data_fraction: float = 0.10

    num_clients: int = 20
    dirichlet_alpha: float = 0.5

    train_frac: float = 0.40
    val_frac: float = 0.30
    test_frac: float = 0.30

    batch_size: int = 32

    optimizer: str = "sgd"
    lr: float = 0.03
    momentum: float = 0.9  # PyTorch SGD default

    communication_rounds: int = 60
    local_steps_per_round: int = 5
    pretrain_iterations: int = 150

    use_kd: bool = False
    kd_epochs: int = 3
    kd_lambda0: float = 0.9
    kd_gap_alpha: float = 0.5
    kd_temperature: float = 1.0

    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "cuda"
