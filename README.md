# rust-mlp-engine

A lightweight, modular **Multilayer Perceptron (MLP)** engine written in pure Rust from first principles, with zero external machine learning frameworks.

Designed as an educational and low-level systems engineering project to explore the mechanics of forward propagation, iterative backpropagation (chain rule), gradient accumulation, and mini-batch optimization directly on the metal.

---

## Features

* **Dynamic Topologies:** Define arbitrary deep neural network architectures using clean slice notation (e.g., `&[2, 8, 8, 1]`).
* **Modular Architecture:** Decoupled separation between activation/cost functions (`activations.rs`), dense layer state/gradients (`layer.rs`), and network-level orchestration (`network.rs`).
* **Mini-Batch SGD:** Built-in gradient accumulation (`dw`, `db`) across arbitrary batch sizes before applying parameter updates (`step`).
* **Configurable Activations:** Supports both **ReLU** and **Sigmoid** activation functions alongside their analytical derivatives.
* **Minimal Dependencies:** Relies solely on `rand` for symmetry-breaking weight and bias initialization.

---

## Project Architecture

```text
rust-mlp-engine/
├── Cargo.toml                  # Crate configuration (rust-mlp-engine)
├── README.md
├── examples/
│   └── xor.rs                  # XOR truth table convergence benchmark
└── src/
    ├── lib.rs                  # Library entry point exposing the neuralnetwork module
    └── neuralnetwork/
        ├── mod.rs              # Module declarations and public re-exports
        ├── activations.rs      # Sigmoid, ReLU, derivatives & MSE cost derivative
        ├── layer.rs            # Dense Layer struct, forward pass, backward pass & SGD step
        └── network.rs          # Network struct, inference (predict) & batch training loop
```

### Core Components

1. **`activations.rs` (`f32`-based math):**
   * Implements `sigmoid`, `dsigmoid`, `relu`, `drelu`, and the Mean Squared Error derivative `dcost(y, t) = 2.0 * (y - t)`.
2. **`layer.rs` (Dense Layer & State):**
   * Stores flattened weight matrices (`weights`), bias vectors (`biases`), and accumulated gradient buffers (`dw`, `db`).
   * Executes linear transformations ($z = W \cdot x + b$), non-linear activations, local gradient backpropagation (`backward`), and parameter updates (`step`).
3. **`network.rs` (Orchestration):**
   * Connects sequential `Layer` instances dynamically via `Network::new(&[...])`.
   * Records forward activations across all layers (`Vec<Vec<f32>>`) to compute reverse-mode differentiation iteratively without recursion.

---

## Quick Start

### Prerequisites

* [Rust & Cargo](https://rustup.rs/) (Edition 2024 or newer)

### Running the XOR Benchmark

Clone the repository and execute the included XOR example:

```bash
git clone https://github.com/YOUR_USERNAME/rust-mlp-engine.git
cd rust-mlp-engine
cargo run --example xor
```

Expected output after 15,000 epochs:

```text
=== RESULTADO DA PORTA XOR ===
In: (0, 0) | Esperado: 0 | Pred: 0.0012 -> 0
In: (1, 0) | Esperado: 1 | Pred: 0.9985 -> 1
In: (0, 1) | Esperado: 1 | Pred: 0.9984 -> 1
In: (1, 1) | Esperado: 0 | Pred: 0.0015 -> 0
```

--------------------------------------------------------------------
