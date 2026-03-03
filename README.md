# LubZero - AlphaZero-style Molecular Structure Generation

LubZero is a family of projects that apply **AlphaZero-style Monte Carlo Tree Search (MCTS) + neural network** approaches to **de novo molecular generation** and property optimization.

This repository contains three related but progressively more advanced implementations:

| Project                  | Purpose                                                                 | Key Features                                                                 | Best For                          |
|--------------------------|-------------------------------------------------------------------------|------------------------------------------------------------------------------|-----------------------------------|
| `lubzero_toy`            | Minimal proof-of-concept                                                | Simplest AlphaZero + molecule building loop, single atom addition           | Understanding the core algorithm  |
| `lubzero_gpushare`       | GPU-sharing & parallel molecule generation                              | Multi-process, shared GPU inference, experience replay buffer, real training | Scaling up generation throughput  |
| `lubzero_multi_target`   | Multi-objective molecular optimization                                  | Fragment-based building, GINEConv, LogP + QED simultaneous optimization      | Practical multi-property drug-like molecule design |

## Project Overview

### 1. lubzero_toy
The most basic version — used to verify that the AlphaZero algorithm can actually work on discrete molecule construction space.

- Starts from methane (C)
- Adds carbon atoms one by one (single atom extension)
- Uses a very simple GCN policy-value network
- Pure MCTS-guided self-play + policy/value training

→ Good first project to understand how MCTS + NN learns to build molecules.

### 2. lubzero_gpushare
Production-oriented version that focuses on **efficient GPU utilization** and **high-throughput molecule generation**.

Main technical features:

- Multiple worker processes sharing the **same GPU** for inference
- Model weights periodically synced from main process
- Experience collection → replay buffer → batched PPO-like training
- Multiprocessing with torch.multiprocessing (spawn)
- Memory-efficient design (CPU tensor storage, GPU only during forward/backward)

This version is suitable as the backbone for large-scale self-play and training.

### 3. lubzero_multi_target
The most advanced variant — designed for **real multi-objective molecule optimization**.

Key improvements:

- Fragment-based construction (C, ether, ester, phenyl, cyclohexyl, etc.)
- 20-dimensional rich atom features + 2D edge features (bond type & polarity)
- GINEConv (Graph Isomorphism Network with Edge features)
- Multi-objective reward: **LogP + QED** (with dynamic weight scheduling across training phases)
- Fragment type penalty mechanism to avoid overusing certain functional groups
- Three-phase training strategy: high LogP → balanced → high QED

This is the version closest to practical use in lead-optimization or property-directed molecule generation tasks.

## Repository Structure

