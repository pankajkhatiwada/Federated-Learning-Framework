# simulation_fed_av

Federated Learning (FedAvg) simulation on **MedMNIST v2 – OrganAMNIST**, following the setup described in `implementation.md`:

- Dataset: OrganAMNIST (11 classes, 28×28), using **10%** of the full dataset
- Non-IID partitioning: **Dirichlet** with **α = 0.5**
- Clients: **20 / 30 / 40 / 50**
- Per-client split: **40% train / 30% val / 30% test**
- Algorithm: **FedAvg**
- Model: `LeNet5V` (modified LeNet-5)
- Optimizer: SGD, lr=0.007, momentum=0.0 (PyTorch default)
- Communication rounds: 50
- Local steps per round: 1
- Pretraining: 150 iterations

## 1) Setup

### Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

> Notes
> - First run will download OrganAMNIST into `./data/`.
> - GPU is used automatically if available (when `--device auto`).

## 2) Run experiments

### Single run (matches the defaults in `implementation.md`)

```bash
python run_fedavg.py --num_clients 20
```

Defaults come from `fed_sim/config.py` (`ExperimentConfig`). Any CLI flag you pass overrides those defaults.

### Run all client counts (20/30/40/50)

```bash
python run_fedavg.py --run_all
```

### Select device

```bash
python run_fedavg.py --device cuda   # force GPU
python run_fedavg.py --device cpu    # force CPU
python run_fedavg.py --device auto   # default
```

### Runtime logging

Logging is enabled by default. You can control verbosity and optionally write logs to a file:

```bash
python run_fedavg.py --num_clients 20 --log_level INFO
python run_fedavg.py --num_clients 20 --log_level DEBUG
python run_fedavg.py --num_clients 20 --log_file logs/run_20_clients.log
python run_fedavg.py --num_clients 20 --lr 0.03 --momentum 0.9
```

During runtime you will see:
- dataset size and fraction used
- client partition size summary (min/mean/max)
- pretraining start/end (if enabled)
- per-round global test metrics (loss/accuracy)

### Knowledge distillation (optional)

Your `implementation.md` lists KD settings “if applied”. Enable KD with:

```bash
python run_fedavg.py --num_clients 20 --use_kd
```

KD uses a teacher copy of the current global model on each client and blends hard CE loss with a soft KL term.

## 3) Expected output

At the end of a run, a summary line is printed, e.g.:

```text
clients=20 rounds=50 test_acc=0.7xxx test_loss=0.xxxx device=auto
```

## 4) Project layout

- `run_fedavg.py`: thin entry point
- `fed_sim/run.py`: CLI + experiment orchestration
- `fed_sim/data.py`: OrganAMNIST loading + 10% subset
- `fed_sim/partition.py`: Dirichlet non-IID partitioning
- `fed_sim/model.py`: `LeNet5V` model
- `fed_sim/client.py`: local training + optional KD
- `fed_sim/server.py`: FedAvg aggregation + evaluation

## 5) Reproducibility

Use `--seed` to control randomness.

```bash
python run_fedavg.py --num_clients 20 --seed 123
```
