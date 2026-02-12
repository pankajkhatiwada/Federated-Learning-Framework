# B. Dataset and Client Configuration

## 1. Dataset

We utilize medical imaging datasets from the **MedMNIST v2 benchmark**, specifically:

- **Dataset Name:** OrganAMNIST  
- **Domain:** Abdominal CT Organ Classification  
- **Number of Classes:** 11  
- **Image Size:** 28 × 28  
- **Usage:** 10% of the full dataset  

OrganAMNIST is derived from abdominal CT scans and supports multi-class organ classification across 11 categories. It is suitable for healthcare-oriented federated learning scenarios due to its standardized structure and balanced class setup.

To ensure controlled experimentation and computational feasibility, only **10% of the full dataset** is used.

---

## 2. Federated Client Configuration

To simulate realistic healthcare federated learning (FL) environments:

- The dataset is partitioned across:
  - 20 clients  
  - 30 clients  
  - 40 clients  
  - 50 clients  

Each client represents an independent healthcare institution such as:

- Hospitals  
- Clinics  
- Diagnostic centers  
- Municipal healthcare units  

---

### Non-IID Data Simulation

Since real-world healthcare data is inherently heterogeneous, we simulate non-IID distributions using:

- **Partitioning Strategy:** Dirichlet distribution
- **Dirichlet Parameter (α):** 0.5

This induces label distribution skew across clients, reflecting:

- Institutional specialization
- Demographic variation
- Uneven disease prevalence

---

## 3. Dataset Split (Per Client)

Each client dataset is locally divided into:

- **40% Training**
- **30% Validation**
- **30% Testing**

This enables local model validation before participation in global aggregation.

---

# C. Federated Learning Framework

## 1. Federated Algorithm: FedAvg

We evaluate the system using the **Federated Averaging (FedAvg)** algorithm.

FedAvg is a standard baseline in federated learning where:

1. The server initializes a global model.
2. Selected clients receive the global model.
3. Each client performs local training.
4. Clients send updated model parameters to the server.
5. The server aggregates updates using weighted averaging.
6. The updated global model is redistributed.

### Global Aggregation Rule

Let:

- \( w_t \) be the global model at round \( t \)
- \( w_t^k \) be the updated model from client \( k \)
- \( n_k \) be the number of samples at client \( k \)
- \( N = \sum_k n_k \)

Then the aggregation is:

\[
w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{N} w_t^k
\]

This ensures that clients with more data contribute proportionally to the global update.

---

# D. Parameter Settings

All experiments are implemented in:

- **Python**
- **PyTorch**
- **CUDA-enabled GPU**

Unless otherwise stated, the following settings are used.

---

## 1. Model Architecture: `lenet5v`

A modified variant of LeNet-5 consisting of:

- 2 Convolutional layers:
  - Batch Normalization
  - ReLU activation
  - Max Pooling
- 3 Fully connected layers with ReLU activation
- Output layer:
  - 11 neurons (for 11 organ classes)

---

## 2. Optimization Settings

- **Optimizer:** Stochastic Gradient Descent (SGD)
- **Learning Rate:** 0.007
- **Momentum:** Default PyTorch value
- **Batch Size:** 32

---

## 3. Federated Training Configuration

- **Communication Rounds:** 50  
- **Local Update Steps per Round:** 1  
- **Pretraining Iterations:** 150  
- **Active Clients per Experiment:** 20 / 30 / 40 / 50  

---

## 4. Knowledge Distillation Settings (If Applied)

- **Distillation Epochs:** 3  
- **Initial Distillation Weight (λ₀):** 0.9  
- **Alpha (Gap Sensitivity):** 0.5  

---

## 5. Experimental Hardware

- All experiments are conducted on:
  - **GPU (CUDA-enabled)**

---

# Summary of Experimental Setup

| Component | Setting |
|------------|----------|
| Dataset | OrganAMNIST |
| Dataset Usage | 10% |
| Clients | 20 / 30 / 40 / 50 |
| Data Distribution | Dirichlet Non-IID (α = 0.5) |
| Train/Val/Test Split | 40% / 30% / 30% |
| Federated Algorithm | FedAvg |
| Model | Modified LeNet-5 (lenet5v) |
| Optimizer | SGD (lr = 0.007) |
| Batch Size | 32 |
| Communication Rounds | 50 |
| Local Steps | 1 |
| Pretraining | 150 iterations |
| Distillation Epochs | 3 |
| λ₀ | 0.9 |
| Alpha | 0.5 |
| Hardware | GPU (CUDA-enabled) |

---
