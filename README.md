# rust-mlp-engine

A modular, from-scratch Multi-Layer Perceptron (MLP) engine written in pure Rust, with no external ML frameworks. Built to explore and experiment with the low-level mechanics of neural networks—forward propagation, backpropagation, optimization, and reproducible benchmarking.

## What's Implemented

- **Modular Architecture (`src/modules/`):** Dynamic network composition (`Sequential`), dense layers (`Linear`), activation layers, and Xavier weight initialization.
- **Core Math (`src/math/`):** Mathematical utilities, activation functions (e.g., Sigmoid, ReLU), and their derivatives.
- **Optimizers (`src/optim/`):** A shared optimizer interface with **BGD** (Batch Gradient Descent) and **Adam** (with bias correction).
- **Training Pipeline (`src/train.rs`, `src/data.rs`):** A dedicated `Trainer` loop and dataset structures for batch-based training.
- **Reporting (`src/report.rs`):** Structured output for tracking evaluation metrics during and after training.
- **Examples & Benchmarks (`examples/`):** Ready-to-run experiments covering both single-run validation and multi-seed optimizer/topology comparisons.

## Project Structure

```text
src/
├── lib.rs       # Public API exports
├── data.rs      # Dataset structures
├── math/        # Core math & activation functions
├── modules/     # Layers, Sequential model, and initialization
├── optim/       # Optimizer trait, BGD, and Adam
├── report.rs    # Evaluation report formatting
└── train.rs     # Training loop (Trainer)

examples/
├── xor.rs       # Single-seed XOR training example
└── xor_seeds.rs # 100-seed XOR benchmark (BGD vs Adam)
```

## Quick Start

### Prerequisites
- Rust & Cargo (Edition 2024 or newer)

### Running the XOR Example
Clone the repository and execute the included XOR example:

```bash
git clone [https://github.com/jp-snsilva/rust-mlp-engine.git](https://github.com/jp-snsilva/rust-mlp-engine.git)
cd rust-mlp-engine
cargo run --release --example xor
```

Expected output after 10,000 epochs:

```text
┌────────────────────────────────────────────────────┐
│ RUST-MLP-ENGINE EVALUATION REPORT                  │
├────────────────────────────────────────────────────┤
│ Precision                                      f32 │
│ Epochs                                       10000 │
│ Elapsed                                   64.27 ms │
│ Throughput                        622329 samples/s │
│ Final loss                                0.000284 │
├────────────────────────────────────────────────────┤
│ Linear layers                                    2 │
│ Params (W + B)                         9 (6w + 3b) │
│ Memory footprint                           0.04 KB │
└────────────────────────────────────────────────────┘
  [0, 0] -> target=0.0 | pred=0.0169
  [0, 1] -> target=1.0 | pred=0.9807
  [1, 0] -> target=1.0 | pred=0.9841
  [1, 1] -> target=0.0 | pred=0.0150
```

### Running the 100-Seed Benchmark
To compare optimizers and topologies across 100 random seeds:

```bash
cargo run --release --example xor_seeds
```

This benchmark compares all implemented models from the latest update—feel free to try it out!

## Benchmark Analysis: The `0.125` Plateau

Running `xor_seeds` across **100 random seeds** (`10,000` epochs, `f32`, full-batch `batch_size = 4`, MSE loss, Sigmoid activations, convergence threshold `loss < 0.01`) highlights how topology and optimizer choice interact:

| Configuration | Converged (`loss < 0.01`) | Stuck at `0.125` | Avg Loss | Avg Time |
| :--- | :---: | :---: | :---: | :---: |
| BGD `2-2-1` (`lr=1.0`) | 84 / 100 (84.0%) | 15 | 0.020756 | 27.54 ms |
| Adam `2-2-1` (`lr=0.05`) | 47 / 100 (47.0%) | 40 | 0.071667 | 28.72 ms |
| Adam `2-2-1` (`lr=0.01`) | 54 / 100 (54.0%) | 35 | 0.062090 | 28.76 ms |
| BGD `2-4-1` (`lr=1.0`) | **100 / 100 (100.0%)** | **0** | **0.000242** | 27.71 ms |
| Adam `2-4-1` (`lr=0.05`) | 94 / 100 (94.0%) | 6 | 0.007500 | 31.09 ms |

### Why do some runs stop at `loss = 0.125`?
In a 4-sample XOR dataset under MSE ($\frac{1}{4}\sum (y - \hat{y})^2$), a loss of `0.125` happens when the network gets **3 out of 4 samples right** (or collapses two symmetric inputs to `0.5`, yielding $\frac{1}{4}(0.5^2 + 0.5^2) = 0.125$). In the minimal **`2-2-1`** topology, aggressive initial updates can push Sigmoid neurons into saturation early—where their derivative approaches zero—trapping the optimizer on a flat plateau. Expanding the hidden layer to **`2-4-1`** adds extra degrees of freedom, allowing the network to escape this local minimum (`0%` trapped for BGD, and convergence jumping from `47%` to `94%` for Adam).
