# Pixi RISC-V Validation & Computer Vision Demos

[![PDF Report](https://img.shields.io/badge/Report-PDF-red)](report/Pixi-RISC-V-报告.pdf)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[中文版本](README_CN.md)

A systematic empirical evaluation of the Pixi package manager on the
RISC-V instruction set architecture, conducted under the RISC-V open
source internship program.

This project answers three questions through hands-on experimentation
and benchmarking: Is Pixi truly production-ready on RISC-V? Can
meaningful AI inference workloads run on RISC-V today? And what unique
value does Pixi's task orchestration bring that a default Python
environment lacks?

The validation pipeline covers native installation testing, conda-forge
ecosystem auditing, Lucas-Kanade optical flow tracking at 279 FPS, ONNX
CNN inference at 880 img/s, and a Pixi-orchestrated multi-stage ML
pipeline that demonstrates task dependency chaining. All benchmarks were
collected on a QEMU-emulated RISC-V virtual machine running Ubuntu 24.04.

---

## Table of Contents

1. [Motivation](#motivation)
2. [Environment](#experiment-environment)
3. [Project Structure](#project-structure)
4. [Key Findings](#key-findings)
5. [Getting Started](#getting-started)
6. [Demo Descriptions](#demo-descriptions)
7. [Performance Data](#performance-data)
8. [Discussion](#discussion)
9. [Future Work](#future-work)
10. [References](#references)

---

## Motivation

### Why RISC-V matters

RISC-V is an open, royalty-free instruction set architecture that has
rapidly gained traction across embedded systems, edge computing, and
increasingly, server-class deployments. Its openness enables a new
generation of domestically designed processors, making it strategically
important for building independent computing infrastructure. However,
a processor without a software ecosystem is silicon without purpose:
RISC-V's long-term viability depends on the availability of development
tools, libraries, and package managers that developers rely on daily.

### The Python-on-RISC-V gap

Python dominates AI research and deployment, and the conda ecosystem
(Anaconda, Miniconda, Miniforge) is how most data scientists and ML
engineers manage their Python environments. Yet Anaconda does not
officially support the RISC-V ISA. Developers working on RISC-V hardware
-- whether on physical boards like Milk-V, VisionFive 2, or Sophgo SG2042,
or inside QEMU-based emulated environments -- are forced to rely on system
package managers (`apt`, `dnf`) alone, missing out on the reproducible,
per-project environment management that conda provides. This gap is
particularly painful for AI workloads where dependency versioning is
critical for reproducibility.

### Enter Pixi

Pixi, developed by prefix.dev, is a cross-platform package and project
manager built on the conda ecosystem. It combines conda's package
resolution with a task-based workflow system similar to `npm run` or
`make`. In June 2025, prefix.dev published a technical blog post
officially announcing RISC-V support and demonstrating Pixi running on
Milk-V hardware. This project independently verifies these claims and
assesses whether Pixi is genuinely usable for production AI workloads
on RISC-V.

### Evaluation framework

Rather than merely confirming that Pixi installs and prints a version
number, we designed a four-dimensional assessment:

1. **Installation and core functionality.** Can Pixi be installed natively
   on RISC-V without cross-compilation? Do `pixi init`, `pixi run`, and
   `pixi info` behave correctly under emulation?

2. **Ecosystem readiness.** How complete is conda-forge's package coverage
   for the `linux-riscv64` platform? Which critical AI/ML packages are
   available, and which are absent?

3. **Real-world CV workloads.** Beyond hello-world examples, can we run
   computationally meaningful computer vision tasks -- Lucas-Kanade
   optical flow tracking and CNN inference via ONNX -- and obtain
   throughput exceeding real-time thresholds?

4. **Pixi's unique value.** What can Pixi's task orchestration provide
   that a default Python installation with `pip` and `venv` cannot easily
   replicate? This question is answered concretely through a multi-stage
   ML pipeline demo (Demo P).

The computer vision validation covers two contrasting paradigms: a
classical algorithm relying on hand-crafted features and iterative
optimisation (Lucas-Kanade optical flow), and a learned model exercising
the platform's ability to execute deep learning operator graphs (ONNX
CNN inference). Together, they provide a representative picture of what
RISC-V can deliver for vision applications today.

---

## Experiment Environment

The full experiment was conducted inside a software-emulated RISC-V
environment. While emulation introduces a performance penalty, it provides
a reproducible, zero-cost platform for functional verification and
relative benchmarking.

### Host Machine

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core i7-13700H (14 cores, 20 threads) |
| RAM | 16 GB DDR5 |
| Storage | 1 TB NVMe SSD |
| Host OS | Windows 11 Home China |
| Subsystem | WSL 2 + Ubuntu 24.04 |
| WSL Memory | ~15 GB allocated |

### RISC-V Virtual Machine

| Parameter | Value |
|-----------|-------|
| Emulator | QEMU 8.2.2 (`qemu-system-riscv64`) |
| Machine model | `virt` |
| CPU architecture | `rv64imafdch` (4 vCPUs) |
| RAM | 4 GB |
| System image | Ubuntu 24.04.4 LTS preinstalled-server-riscv64 |
| Kernel | Linux 6.17.0-14-generic |
| Firmware | OpenSBI v1.7 + U-Boot S-mode |
| Networking | QEMU user-mode with port forwarding (2222->22) |
| Disk | ~12 GB usable after setup |

### Software Stack

| Package | Source | Version |
|---------|--------|---------|
| Python | Ubuntu APT | 3.12.3 |
| NumPy | Ubuntu APT | 1.26.4 |
| scikit-learn | Ubuntu APT | 1.4.1 |
| OpenCV | Ubuntu APT | 4.6.0 |
| ONNX | Ubuntu APT | 1.14.1 |
| Pillow | Ubuntu APT | 10.3.0 |
| Pixi | Official binary | 0.73.0 (riscv64gc) |

All packages except Pixi itself were installed via `apt` rather than
through conda-forge. The rationale is explained in the discussion section
below.

---

## Project Structure

```
.
├── README.md                    # This file (English)
├── README_CN.md                 # Chinese version
├── LICENSE                      # MIT license
├── .gitignore
├── report/
│   ├── Pixi-RISC-V-报告.pdf      # Compiled technical report (5 pages)
│   ├── Pixi-RISC-V-报告.tex      # LaTeX source (IEEE double-column)
│   └── Pixi-RISC-V-实验报告.md    # Raw Markdown experiment log
├── figures/
│   ├── fig_pipeline.pdf         # Figure 1: experiment pipeline overview
│   ├── fig_flow.pdf             # Figure 2: optical flow tracking results
│   ├── fig_dnn.pdf              # Figure 3: DNN inference latency chart
│   └── fig_bench.pdf            # Figure 4: performance benchmark summary
├── pixi.toml                     # Pixi project manifest with task definitions
├── data/
│   └── trajectory_data.json     # Raw corner trajectory data (120 frames)
└── src/
    ├── demo_optical_flow.py     # Lucas-Kanade optical flow demo
    ├── demo_dnn_inference.py    # ONNX CNN classification demo
    ├── demo_pixi_ml_pipeline.py # Pixi-orchestrated ML pipeline demo
    └── benchmark.py             # Comprehensive benchmark suite
```

---

## Key Findings

### 1. Pixi provides genuine native RISC-V support

The official installation script (`pixi.sh/install.sh`) detects the RISC-V
architecture through `uname -m` and downloads the correct `riscv64gc`
binary tarball from GitHub Releases -- no environment variables, no manual
URL construction, no cross-compilation toolchain. The `file` command
confirms the binary as an ELF 64-bit LSB pie executable for UCB RISC-V
with the RVC compressed instruction extension (`rv64imafdch`) and
double-precision floating-point ABI.

Beyond installation, Pixi's core features work correctly on
`linux-riscv64`: `pixi init` scaffolds a project, `pixi run` dispatches
tasks, `pixi info` reports accurate platform diagnostics, and
`pixi task list` enumerates all defined tasks from `pixi.toml`. The
manifest parsing and task dispatch behave identically to x86-64.

The significance: Pixi is the first conda-ecosystem tool to offer
first-class, out-of-the-box RISC-V support. For teams building
cross-platform AI tooling that targets RISC-V, Pixi provides a unified
workflow layer that was previously unavailable.

### 2. Conda-forge is effectively unavailable for RISC-V

This is the major caveat. `pixi add python` fails with "No candidates
were found for python * on linux-riscv64." This is not a Pixi bug -- it
reflects conda-forge's current build infrastructure, which targets
`linux-64`, `osx-64`, `osx-arm64`, `win-64`, `linux-aarch64`, and
`linux-ppc64le`, but not `linux-riscv64`. The RISC-V target is listed as
"experimental" in conda-forge's documentation; fewer than 0.1% of
packages carry `linux-riscv64` artifacts.

Critically, every major AI/ML package lacks a RISC-V conda-forge build:
Python, NumPy, scikit-learn, OpenCV, PyTorch, TensorFlow, JAX. Pixi's
package management (`pixi add`, `pixi install`) is therefore currently
unusable on RISC-V. Its task system, however, is completely independent
of conda package availability and remains fully functional.

This finding is the most likely to become outdated -- as RISC-V hardware
proliferates and CI/CD providers (GitHub Actions, GitLab CI) offer
RISC-V runners, conda-forge will eventually bootstrap `linux-riscv64`
builds for core packages.

### 3. Ubuntu APT provides a surprisingly complete RISC-V package ecosystem

In sharp contrast to conda-forge, Ubuntu 24.04 Server for RISC-V ships
precompiled binaries for virtually every library needed for traditional
ML and CV development. The following are all available via `apt install`:

- NumPy 1.26.4, SciPy 1.11.4
- scikit-learn 1.4.1
- OpenCV 4.6.0 (with DNN module)
- ONNX Python library 1.14.1
- Pillow 10.3.0 (PIL fork)
- mlpack 4.4.0 (C++ ML library)

Only deep learning frameworks (PyTorch, TensorFlow, JAX) are absent from
both conda-forge and APT -- a limitation of upstream build infrastructure,
not Ubuntu's packaging.

This makes a hybrid strategy viable: use `apt` for dependency
installation and Pixi's task system for workflow orchestration. The
`pixi.toml` file defines declarative tasks with dependency chains, while
the underlying Python packages come from the system. This approach
preserves the core value of Pixi (structured, reproducible task execution)
even when its package management layer is unavailable.

### 4. Pixi's task system is the real value proposition on RISC-V today

Since conda-forge packages are unavailable, the question naturally arises:
if packages must come from `apt`, what does Pixi add over a raw Python
installation? The answer lies in task orchestration.

A `pixi.toml` file with declarative task definitions and `depends-on`
chains replaces ad-hoc shell scripts and Makefiles with a cross-platform,
self-documenting workflow definition. The ML pipeline demo (Demo P below)
demonstrates this concretely: three independent stages -- preprocess,
train, evaluate -- are chained so that `pixi run full-pipeline` executes
them in order with clean error propagation. If any stage fails (missing
data, training divergence, evaluation crash), Pixi halts immediately
rather than silently continuing with corrupted intermediate state.

In a default Python setup, achieving the same requires either:

- Manual sequential execution (forgetting a step, running in wrong order)
- A handwritten shell script (Bash-specific, no `depends-on` semantics)
- A Makefile (unfamiliar syntax, platform-dependent behavior)
- README instructions (inevitably drift from actual usage)

The `pixi.toml` serves simultaneously as documentation and executable
pipeline definition -- a capability no standard Python toolchain provides.
Additional tasks in the project manifest (`optical-flow`, `dnn-inference`,
`benchmark`, `check-setup`) demonstrate how Pixi can unify diverse
workloads under a single, version-controlled interface.

### 5. Computer vision inference is practically usable on RISC-V

Both CV demos exceeded real-time processing thresholds by wide margins
even under QEMU user-mode emulation, which imposes an estimated 5--10x
slowdown for floating-point workloads:

- Lucas-Kanade optical flow achieved 279 FPS at 640x480 with 12 actively
  tracked Shi-Tomasi corner points across 119 frame pairs. The one-time
  corner detection cost was 130 ms; per-frame tracking averaged 3.39 ms.

- ONNX CNN inference on a 2-conv net (28x28 grayscale, 10 classes,
  ~9,100 parameters) reached 880 img/s with a median latency of 1.08 ms.
  All six operator types (Conv2D, ReLU, MaxPool, Flatten, Gemm, Softmax)
  executed correctly on the RISC-V backend.

- NumPy float32 matrix multiplication maintained a stable ~0.3 GFLOPS
  across a 64x range of problem sizes (100x100 to 800x800), indicating
  that the RISC-V floating-point pipeline scales predictably and that
  emulation overhead is roughly constant across workload sizes.

The key insight: RISC-V can already serve as an inference platform for
moderate-complexity vision workloads. Physical hardware (Sophgo SG2042,
SpacemiT K1) would deliver proportionally higher throughput, likely in
the range of 1,500--3,000 FPS for optical flow and 4,000--9,000 img/s
for DNN inference based on the estimated emulation penalty factor.

---

## Getting Started

### Prerequisites

A RISC-V environment is required. This can be either a physical board
(Milk-V, VisionFive 2, Sophgo SG2042, SpacemiT K1, etc.) or a QEMU
emulated VM. The following instructions assume an Ubuntu 24.04 RISC-V
system with Python 3.12+ already available.

If you need to set up a QEMU RISC-V VM from scratch, the high-level
steps are: (1) Download the Ubuntu 24.04 preinstalled-server-riscv64
image from ubuntu.com/download/risc-v; (2) Extract the `.img.xz` file;
(3) Install QEMU 8.2+ on your host (`apt install qemu-system-misc` on
Linux or via WSL on Windows); (4) Boot with:

```bash
qemu-system-riscv64 \
  -machine virt -cpu rv64imafdch -smp 4 -m 4G \
  -bios /path/to/fw_dynamic.bin \
  -drive file=ubuntu-24.04-preinstalled-server-riscv64.img,format=raw,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::2222-:22 \
  -device virtio-net-device,netdev=net0 \
  -nographic
```

This project's VM used the configuration documented in the Environment
section. SSH access is then available at `localhost:2222` with the
default `ubuntu` user.

### 1. Install Pixi

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Verify the installation:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
pixi --version      # Should print 0.73.0 or later
pixi info           # Should report platform: linux-riscv64
```

### 2. Install system dependencies

Since conda-forge lacks RISC-V packages, install all Python libraries
through APT:

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-numpy \
    python3-opencv python3-sklearn python3-onnx python3-pillow
```

### 3. Clone this repository

```bash
git clone https://github.com/echobird233/pixi-riscv-vision-validation.git
cd pixi-riscv-vision-validation
```

### 4. Explore available Pixi tasks

The project's `pixi.toml` defines all available tasks:

```bash
pixi task list
```

Expected output: `preprocess`, `train`, `evaluate`, `full-pipeline`,
`optical-flow`, `dnn-inference`, `benchmark`, `check-setup`.

### 5. Run the Pixi-orchestrated ML pipeline (flagship demo)

This is the demo that showcases Pixi's unique value. A single command
chains three ML stages:

```bash
pixi run full-pipeline
```

Expected output: scikit-learn digits dataset loaded (1,797 samples, 8x8
grayscale images, 10 classes), SVM trained with 5-fold grid search over
16 (C, gamma) combinations, test accuracy approximately 99%, confusion
matrix plot saved as PDF to `/tmp/pixi_pipeline_confusion.pdf`.

Individual stages can also be run independently for debugging or
incremental development:

```bash
pixi run preprocess   # Load data, normalise, train/test split
pixi run train        # SVM grid search training
pixi run evaluate     # Test-set evaluation and visualisation
```

### 6. Run the optical flow demo

```bash
pixi run optical-flow
```

Or directly: `python3 src/demo_optical_flow.py`

Expected output: 120 frames of synthetic 640x480 video generated, 12
Shi-Tomasi corner points detected on frame 0, Lucas-Kanade pyramidal
tracking across all 119 frame pairs, per-frame timing statistics printed,
and a result image saved to `/tmp/optical_flow_result.png`.

### 7. Run the DNN inference demo

```bash
pixi run dnn-inference
```

Expected output: a 2-conv CNN ONNX model (~9.1K parameters, 37 KB) is
built programmatically via the ONNX helper API, loaded into OpenCV DNN,
and 20 inference passes are executed on random 28x28 inputs. Per-sample
timing and aggregate statistics (mean, median, std, P95, throughput) are
printed.

### 8. Run the full benchmark suite

```bash
pixi run benchmark
```

This script reproduces all performance data presented in the technical
report: optical flow frame timing distributions, DNN inference latency
across 20 post-warmup samples, and NumPy float32 matrix multiplication
across five sizes (100x100 to 800x800) with GFLOPS derivation.

### Troubleshooting

- **"pixi: command not found"**: Ensure `$HOME/.pixi/bin` is in your PATH.
  Add `export PATH="$HOME/.pixi/bin:$PATH"` to `~/.bashrc`.
- **"No candidates were found for * on linux-riscv64"**: Expected. Use
  `apt` for package installation and Pixi for task orchestration only.
- **OpenCV import error**: Ensure `python3-opencv` is installed from APT.
  Do not mix with pip-installed OpenCV variants.
- **matplotlib backend error**: On headless RISC-V VMs, matplotlib
  defaults to the Agg backend, which works for file output. If you see
  display errors, set `export MPLBACKEND=Agg`.

---

## Demo Descriptions

### Demo P: Pixi-Orchestrated Multi-Stage ML Pipeline

**Why this demo matters.** The critical question "What can Pixi do that a
default Python setup cannot?" is answered by this demo. A multi-stage ML
workflow typically requires a shell script, a Makefile, or manual sequential
execution to chain together data preprocessing, model training, and evaluation.
Pixi's task system replaces all of these with a single declarative file.

**Pipeline.** Three independently runnable stages, each a subcommand of a
single Python script:

1. `pixi run preprocess` -- Load the scikit-learn digits dataset (1797 samples,
   8x8 grayscale images, 10 classes), normalise pixel values to [0,1], perform
   an 80/20 stratified train/test split, and persist the arrays to disk.

2. `pixi run train` -- Train an SVM classifier (RBF kernel) with 5-fold
   grid search over 16 (C, gamma) combinations. The best estimator is
   serialised with pickle for the evaluation stage to consume.

3. `pixi run evaluate` -- Load the trained model, predict on the held-out
   test set, and produce three artefacts: a JSON classification report with
   per-class precision/recall/F1 scores, a confusion matrix plot (PDF), and
   per-sample inference timing.

The orchestration entry point is `pixi run full-pipeline`, which declares
`preprocess`, `train`, and `evaluate` as task dependencies. Pixi resolves
the dependency graph and executes them in order. If any stage fails, Pixi
stops the pipeline with a clear error -- no partial results, no silent
corruption.

**What Pixi provides here that pip/venv does not:**

| Concern | Default Python approach | Pixi approach |
|---------|------------------------|---------------|
| Pipeline definition | Shell script / Makefile / README instructions | `pixi.toml` tasks with `depends-on` |
| Cross-platform execution | `#!/bin/bash` is not portable | Same `pixi run` commands on any OS |
| Documentation | README drifts from actual commands | `pixi.toml` is the single source of truth |
| Error handling | Script continues past failures unless `set -e` is remembered | Pixi stops on first task failure |
| Onboarding a new developer | Read the README, find the scripts, guess the order | `pixi run full-pipeline` |

**Results.** On the RISC-V QEMU VM described above, the full pipeline completes
in approximately 4.5 seconds. The SVM achieves ~99% test accuracy on the digits
classification task. All intermediate artefacts are written to
`/tmp/pixi-pipeline-data/` for inspection.

### Demo C: Lucas-Kanade Optical Flow Tracking

**Algorithm.** Shi-Tomasi corner detection on the first frame identifies
high-quality feature points (regions with significant eigenvalues in both
spatial gradient directions). Lucas-Kanade pyramidal optical flow then
tracks these points across successive frames using an iterative
coarse-to-fine search over three pyramid levels.

**Synthetic scene.** A 120-frame, 640x480 video is generated with four
circular targets moving at different velocities. Targets bounce off frame
boundaries to maintain visibility throughout the sequence. This controlled
scene eliminates real-world confounds such as lighting changes and motion
blur, allowing the benchmark to focus purely on algorithmic throughput.

**Parameters.** Shi-Tomasi quality level 0.01, minimum corner distance 20
pixels, maximum 30 corners. LK window size 21x21, 3 pyramid levels,
termination after 30 iterations or 0.01 epsilon.

**Results.** 12 corner points were detected and all remained active across
all 119 tracking iterations without loss or significant drift. Per-frame
tracking averaged 3.39 ms (median 3.39 ms, std 0.97 ms, P95 4.38 ms),
yielding an effective throughput of 279 FPS. The one-time Shi-Tomasi
detection cost was 130 ms on the first frame.

### Demo F: ONNX CNN Image Classification

**Motivation.** PyTorch and TensorFlow do not provide RISC-V binary
distributions, making it impossible to train or export models through
conventional deep learning frameworks. This demo demonstrates an
alternative path: constructing a model graph programmatically using the
ONNX helper API, serialising it to the standard ONNX interchange format,
and loading it through OpenCV's DNN module for inference -- all without
any deep learning framework dependency.

**Architecture.** The network is a lightweight two-convolution CNN
designed for 28x28 single-channel input with 10 output classes:

```
Input (1x28x28)
  -> Conv2D(1->8, 3x3, pad=1) -> ReLU -> MaxPool(2x2, s=2)  # 8x14x14
  -> Conv2D(8->16, 3x3, pad=1) -> ReLU -> MaxPool(2x2, s=2) # 16x7x7
  -> Flatten -> Gemm(784->10) -> Softmax                      # 10
```

The model has approximately 9,100 parameters and exports to a 37 KB ONNX
file (opset version 11). All weights are randomly initialised; the demo
validates inference pipeline correctness and throughput rather than
classification accuracy.

**Results.** After 3 warmup passes to eliminate backend compilation
overhead, 20 inference runs yielded a median latency of 1.08 ms
(mean 1.14 ms, std 0.34 ms, P95 1.83 ms), corresponding to a throughput
of approximately 880 images per second. All six operator types -- Conv,
ReLU, MaxPool, Flatten, Gemm, and Softmax -- executed correctly on the
RISC-V backend.

---

## Performance Data

All measurements were taken inside the QEMU RISC-V VM described above.
Emulation introduces an estimated 5-10x slowdown for floating-point
workloads compared to native RISC-V hardware, so these figures should be
interpreted as conservative lower bounds.

### Matrix Multiplication (NumPy float32)

| Matrix Size | Mean Time | Median Time | GFLOPS |
|-------------|-----------|-------------|--------|
| 100 x 100   | 6.68 ms   | 6.65 ms     | 0.299  |
| 200 x 200   | 52.69 ms  | 52.99 ms    | 0.304  |
| 300 x 300   | 176.32 ms | 175.68 ms   | 0.306  |
| 500 x 500   | 816.08 ms | 815.82 ms   | 0.306  |
| 800 x 800   | 3187.93 ms| 3288.41 ms  | 0.321  |

The GFLOPS figure remains stable at approximately 0.3 across a 64x
range of problem sizes, indicating that the RISC-V floating-point
pipeline scales well and the emulation overhead is roughly constant.

### Optical Flow Tracking

| Metric | Value |
|--------|-------|
| Frame resolution | 640 x 480 |
| Total frames | 120 |
| Corners detected | 12 |
| Corners retained | 12 (100%) |
| Shi-Tomasi detection | 130.47 ms (one-time) |
| LK per-frame mean | 3.39 ms |
| LK per-frame median | 3.39 ms |
| LK per-frame std | 0.967 ms |
| LK per-frame P95 | 4.38 ms |
| LK per-frame max | 12.82 ms |
| Effective FPS | 279 |

### DNN Inference

| Metric | Value |
|--------|-------|
| Model size | 37,061 bytes |
| ONNX opset | 11 |
| DNN layers | 11 |
| Tests (after warmup) | 20 |
| Mean latency | 1.14 ms |
| Median latency | 1.08 ms |
| Std latency | 0.340 ms |
| Min latency | 0.84 ms |
| Max latency | 2.25 ms |
| P95 latency | 1.83 ms |
| Throughput | 880 img/s |

---

## Discussion

### Why system packages instead of conda?

The decision to use `apt` for Python library installation was driven by
necessity rather than preference. Conda-forge currently builds packages
for `linux-64` (x86-64), `osx-64`, `osx-arm64`, `win-64`, `linux-aarch64`,
and `linux-ppc64le`, but not for `linux-riscv64`. The RISC-V target is
listed as "experimental" in conda-forge's documentation, and fewer than
0.1% of packages have RISC-V builds available.

This situation will improve as RISC-V hardware becomes more widespread
and CI/CD providers offer RISC-V runners. Until then, the recommended
strategy is to install system packages via `apt` for dependencies and
use Pixi's task system -- not its package management -- for workflow
orchestration. The `pixi.toml` file still provides value through
declarative task definitions and cross-platform configuration, even
when the underlying packages come from the system rather than from
conda.

### Emulation vs. physical hardware

All benchmarks in this report were collected under QEMU user-mode
emulation, which translates RISC-V guest instructions to x86-64 host
instructions at runtime. This translation layer imposes a 5-10x
performance penalty for compute-bound workloads. Consequently, the
absolute GFLOPS and FPS numbers reported here should be treated as
conservative estimates. On physical RISC-V silicon such as the
Sophgo SG2042 (64 cores, 2.0 GHz) or the SpacemiT K1 (8 cores, 1.6 GHz),
we would expect proportionally higher throughput.

Nevertheless, the relative comparisons -- such as GFLOPS stability across
matrix sizes and the ratio of optical flow to DNN performance -- are
expected to hold across emulated and physical environments, because the
emulation overhead is roughly uniform across workload types.

### What is currently impossible on RISC-V

**Model training.** While ONNX-based inference works, training deep
learning models on RISC-V remains impractical. PyTorch and TensorFlow
have no RISC-V binary distributions, and compiling either framework from
source on a QEMU VM would take days to weeks. For the foreseeable future,
RISC-V will be an inference-only platform for deep learning, with models
trained on x86-64 or ARM64 and deployed via ONNX or similar interchange
formats.

**GPU acceleration.** No major GPU vendor currently offers RISC-V
compatible drivers or libraries. The RISC-V vector extension (RVV) may
eventually provide on-chip acceleration for matrix operations, but
software support is nascent.

**Large language models.** Even with optimised inference runtimes,
running models with billions of parameters on a 4 GB QEMU VM is not
feasible. Testing LLM inference on RISC-V would require a physical board
with at least 8-16 GB of RAM and a quantized model format.

---

## Future Work

Several directions would extend this validation:

- **Physical hardware benchmarking.** Re-running the same benchmark
  suite on a Milk-V Jupiter, VisionFive 2, or Sophgo SG2042 board to
  quantify the QEMU emulation overhead and establish real-world
  performance baselines.

- **ONNX Runtime with RISC-V optimisations.** Testing whether ONNX
  Runtime can leverage the RISC-V vector extension (RVV) for accelerated
  inference, and comparing its throughput against OpenCV DNN.

- **Multi-core scaling analysis.** The current benchmarks use single-core
  Python scripts. Evaluating how optical flow and DNN inference scale
  with additional RISC-V cores would inform hardware provisioning
  decisions.

- **Real dataset evaluation.** Replacing synthetic videos and random
  noise inputs with standard benchmarks (KITTI, MOTChallenge for
  tracking; ImageNet, CIFAR-10 for classification) to validate that
  algorithmic correctness generalises beyond controlled test conditions.

- **Conda-forge bootstrapping.** Once conda-forge CI supports RISC-V
  runners, contributing build recipes for the most critical packages
  (Python, NumPy, OpenCV) to accelerate ecosystem development.

---

## References

- [prefix.dev -- Pixi on RISC-V](https://prefix.dev/blog/pixi-on-riscv)
- [Pixi Documentation](https://pixi.sh/latest/)
- [QEMU RISC-V System Emulation](https://www.qemu.org/docs/master/system/riscv/)
- [Ubuntu RISC-V Images](https://ubuntu.com/download/risc-v)
- [OpenCV DNN Module](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)
- [ONNX Specification](https://github.com/onnx/onnx/blob/main/docs/IR.md)
- [Lucas-Kanade 20 Years On: A Unifying Framework](https://link.springer.com/article/10.1023/B:VISI.0000029098.88989.8f)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
