# GNN-Based Anomaly Detection for 3D Parallelism in Distributed Training Systems

> A research project exploring Graph Neural Network (GNN) approaches for detecting and diagnosing anomalies in distributed deep learning systems utilizing 3D parallelism (data, pipeline, and tensor parallelism).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

## 📋 Table of Contents

- [Overview](#overview)
- [Research Motivation](#research-motivation)
- [System Architecture](#system-architecture)
- [Key Features](#key-features)
- [Datasets](#datasets)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Evaluation](#evaluation)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## 🎯 Overview

This project implements a novel GNN-based approach for anomaly detection and root cause analysis (RCA) in distributed deep learning systems that employ 3D parallelism strategies. Modern large-scale model training combines:

- **Data Parallelism (DP)**: Distributing training data across multiple devices
- **Pipeline Parallelism (PP)**: Splitting model layers across devices
- **Tensor Parallelism (TP)**: Partitioning individual layers across devices

The complexity of these interactions creates unique failure modes and performance bottlenecks that are difficult to detect with traditional monitoring approaches. Our GNN-based system models the distributed training infrastructure as a graph, capturing the intricate dependencies and communication patterns between nodes.

## 🔬 Research Motivation

### The Challenge

Distributed training systems face several critical challenges:

1. **Complex Failure Modes**: Stragglers, communication bottlenecks, memory issues, and synchronization failures
2. **Multi-dimensional Dependencies**: Interactions between data flow, pipeline stages, and tensor shards
3. **Scale**: Training runs involving hundreds or thousands of accelerators
4. **Rapid Detection**: Need for real-time anomaly detection to minimize wasted compute

### Our Approach

We leverage Graph Neural Networks to:

- **Model System Topology**: Represent the distributed system as a heterogeneous graph with nodes (workers, parameter servers) and edges (communication patterns)
- **Capture Temporal Dynamics**: Integrate time-series telemetry data (GPU utilization, network throughput, gradient norms) into node features
- **Learn Complex Patterns**: Use message-passing mechanisms to identify anomalies that span multiple components
- **Provide Interpretability**: Generate root cause analysis through attention mechanisms and graph explanations

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Distributed Training Cluster            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     │
│  │ Worker 1 │  │ Worker 2 │  │ Worker N │  │   PS     │     │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘     │
│       │             │             │             │           │
│       └─────────────┴─────────────┴─────────────┘           │
│                          │                                  │
└──────────────────────────┼──────────────────────────────────┘
                           │ Telemetry Stream
                           ▼
              ┌────────────────────────┐
              │  Data Collection Layer │
              │  - Metrics Aggregator  │
              │  - Event Logger        │
              │  - Trace Collector     │
              └────────┬───────────────┘
                       │
                       ▼
              ┌────────────────────────┐
              │   Graph Construction   │
              │  - Topology Mapping    │
              │  - Feature Engineering │
              │  - Temporal Alignment  │
              └────────┬───────────────┘
                       │
                       ▼
              ┌────────────────────────┐
              │   GNN-based Detector   │
              │  - GAT/GraphSAGE/GCN   │
              │  - Anomaly Scoring     │
              │  - Temporal Attention  │
              └────────┬───────────────┘
                       │
                       ▼
              ┌────────────────────────┐
              │   RCA Engine           │
              │  - Causal Analysis     │
              │  - Graph Explanation   │
              │  - Incident Reports    │
              └────────┬───────────────┘
                       │
                       ▼
              ┌────────────────────────┐
              │   Dashboard & API      │
              │  - Real-time Monitoring│
              │  - Alert Management    │
              │  - Visualization       │
              └────────────────────────┘
```

## ✨ Key Features

- **Real-time Anomaly Detection**: Continuous monitoring with sub-second detection latency
- **Multi-modal Input Processing**: Handles metrics, logs, and distributed traces
- **Heterogeneous Graph Modeling**: Captures different node and edge types in distributed systems
- **Automated Root Cause Analysis**: Identifies failure origins and affected components
- **Scalable Architecture**: Supports clusters with 1000+ workers
- **Interpretable Results**: Provides explanations through attention visualization and subgraph highlighting
- **Integration-Ready**: REST API and dashboard for production deployment

## 📊 Datasets 📚

This research utilizes multiple datasets representing different aspects of distributed training workloads and failure scenarios:


In addition to our primary datasets, the following publicly available datasets can be used for comparative studies, model validation, and extended research in AIOps, distributed systems monitoring, and anomaly detection.

### Large-Scale Cloud Trace Data

#### F-DATA: Fugaku Workload Dataset
- **Data**: [Zenodo](https://zenodo.org/records/11467483)
- **Description**: A Fugaku Workload Dataset for Job-centric Predictive Modelling in HPC Systems
- **Research Paper**: [Predicting Job Completion Times](https://naizhengtan.github.io/doc/papers/liu23predicting.pdf)

#### Google Cluster Data
- **Data**: [GitHub Repository](https://github.com/google/cluster-data/tree/master)
- **Description**: Production cluster traces from Google datacenters

#### Alibaba Cluster Data
- **Data**: [GitHub Repository](https://github.com/alibaba/clusterdata)
- **Description**: Large-scale cluster traces from Alibaba infrastructure

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.8+ (for GPU support)
- Docker and Docker Compose (for production deployment)


## 📁 Project Structure

```
gnn-for-3d-parallelism/
├── src/
│   ├── models/              # GNN model implementations
│   │   ├── gat.py          # Graph Attention Network
│   │   ├── graphsage.py    # GraphSAGE
│   │   └── gcn.py          # Graph Convolutional Network
│   ├── data/               # Data loading and preprocessing
│   │   ├── dataset.py      # Dataset classes
│   │   ├── graph_builder.py# Graph construction
│   │   └── features.py     # Feature engineering
│   ├── detector/           # Anomaly detection engine
│   │   ├── realtime.py     # Real-time detector
│   │   └── batch.py        # Batch processor
│   ├── rca/                # Root cause analysis
│   │   ├── engine.py       # RCA engine
│   │   └── explanation.py  # Explainability methods
│   ├── api/                # REST API
│   │   ├── server.py       # Flask/FastAPI server
│   │   └── routes.py       # API endpoints
│   └── dashboard/          # Web dashboard
│       ├── app.py          # Dashboard application
│       └── components/     # UI components
├── datasets/               # Dataset storage and scripts
│   ├── preprocessing/      # Preprocessing pipelines
│   ├── fault_injection/    # Fault injection scripts
│   └── README.md          # Dataset documentation
├── configs/                # Configuration files
│   ├── model_config.yaml  # Model hyperparameters
│   ├── data_config.yaml   # Data processing configs
│   └── deployment.yaml    # Deployment settings
├── tests/                  # Test suite
│   ├── test_models.py
│   ├── test_rca_integration.py
│   └── test_api.py
├── notebooks/              # Jupyter notebooks for analysis
│   ├── data_exploration.ipynb
│   ├── model_evaluation.ipynb
│   └── case_studies.ipynb
├── docker/                 # Docker configurations
│   ├── Dockerfile
│   └── docker-compose.yml
├── docs/                   # Documentation
│   ├── architecture.md
│   ├── api_reference.md
│   └── research_paper.pdf
├── scripts/                # Utility scripts
│   ├── train.py           # Training script
│   ├── evaluate.py        # Evaluation script
│   └── deploy.py          # Deployment script
├── requirements.txt        # Python dependencies
├── setup.py               # Package setup
├── .env.example           # Environment variables template
└── README.md              # This file
```

## 🔬 Methodology

### Graph Construction

The distributed training system is modeled as a heterogeneous directed graph `G = (V, E)`:

- **Nodes (V)**: Workers, parameter servers, switches, storage nodes
- **Edges (E)**: Communication links, data dependencies, synchronization barriers

**Node Features**:
- System metrics (CPU, GPU, memory utilization)
- Performance counters (throughput, latency)
- Application-level features (batch size, learning rate, gradient statistics)

**Edge Features**:
- Communication volume
- Latency measurements
- Bandwidth utilization

### GNN Architecture

We employ multiple GNN architectures for comparison:

1. **Graph Attention Networks (GAT)**: Learns importance weights for neighbor nodes
2. **GraphSAGE**: Scalable message-passing with neighborhood sampling
3. **Graph Convolutional Networks (GCN)**: Baseline spectral approach

**Model Pipeline**:
```
Input Graph → Feature Embedding → L GNN Layers → Temporal Attention → Anomaly Score
```

### Anomaly Detection Strategy

- **Approach**: Semi-supervised learning with reconstruction loss
- **Objective**: Minimize reconstruction error on normal operations; anomalies produce high error
- **Threshold**: Dynamic threshold based on historical score distribution
- **Online Adaptation**: Continual learning to adapt to workload changes

### Root Cause Analysis

Post-detection, we perform RCA through:

1. **Attention Analysis**: Identify high-attention nodes/edges as potential root causes
2. **Subgraph Extraction**: Extract minimal subgraph exhibiting anomalous behavior
3. **Temporal Backtracking**: Trace anomaly backwards to identify inception point
4. **Causal Inference**: Use interventional analysis to verify hypothesized causes


## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md).

### Development Workflow

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes with clear commit messages
4. Add tests for new functionality
5. Ensure all tests pass (`pytest`)
6. Submit a pull request

### Code Standards

- Follow PEP 8 for Python code
- Use type hints
- Write docstrings for all public functions
- Maintain test coverage above 80%

## 📚 Citation

If you use this work in your research, please cite:

```bibtex
@article{jadhav2024gnn3d,
  title={GNN-Based Anomaly Detection for 3D Parallelism in Distributed Training Systems},
  author={Jadhav, Dev and [Co-authors]},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2024}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA for Megatron-LM framework and infrastructure support
- Google Cloud for TPU research credits
- PyTorch Geometric team for GNN library support

## 📧 Contact

- **Author**: Dev Jadhav
- **Project Link**: [https://github.com/DevJadhav/gnn-for-3d-parallelism](https://github.com/DevJadhav/gnn-for-3d-parallelism)
- **Issues**: [GitHub Issues](https://github.com/DevJadhav/gnn-for-3d-parallelism/issues)

---

**Note**: This is an active research project. Implementation details and results are subject to updates as the research progresses.
