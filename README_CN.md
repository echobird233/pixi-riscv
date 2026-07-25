# Pixi RISC-V 支持验证与计算机视觉应用

[![PDF 报告](https://img.shields.io/badge/报告-PDF-red)](report/Pixi-RISC-V-报告.pdf)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[English Version](README.md)

在 QEMU 模拟的 RISC-V 架构上对 Pixi 包管理器进行系统性技术验证，
评估其生产就绪程度，并运行基于 OpenCV 的计算机视觉工作负载以
测量 RISC-V 平台在 AI 推理任务上的实际能力。

本项目不止于验证 "能否安装"，而是通过动手实验和基准测试回答三个问题：
Pixi 在 RISC-V 上的支持是否已可用于生产？RISC-V 今天能否承载有意义的
AI 推理工作负载？Pixi 的任务编排系统相比默认 Python 环境提供了哪些
独特价值？

验证管线涵盖原生安装测试、conda-forge 生态审计、279 FPS 的 Lucas-Kanade
光流跟踪、880 张/秒的 ONNX CNN 推理，以及一个展示任务依赖链的 Pixi 编排
多阶段 ML 管线。所有基准测试均在 QEMU 模拟的 RISC-V 虚拟机（Ubuntu 24.04）
上采集。

---

## 目录

1. [背景与动机](#背景与动机)
2. [实验环境](#实验环境)
3. [项目结构](#项目结构)
4. [核心发现](#核心发现)
5. [快速开始](#快速开始)
6. [Demo 说明](#demo-说明)
7. [性能数据](#性能数据)
8. [讨论与局限](#讨论与局限)
9. [未来工作](#未来工作)
10. [参考资料](#参考资料)

---

## 背景与动机

### RISC-V 的重要性

RISC-V 是一种开放、免版税的指令集架构，近年从嵌入式系统迅速扩展到
边缘计算乃至服务器级部署场景。其开放性使新一代自主设计的处理器成为可能，
对构建独立计算基础设施具有战略意义。然而，处理器若缺少软件生态则形同虚设：
RISC-V 的长期生命力取决于开发者日常依赖的开发工具、函数库和包管理器是否就绪。

### Python 在 RISC-V 上的缺口

Python 在 AI 研究和部署中占据核心地位，conda 生态（Anaconda、Miniconda、
Miniforge）是数据科学家和 ML 工程师管理 Python 环境的主流方式。但 Anaconda
官方不提供对 RISC-V ISA 的支持。在 RISC-V 硬件上工作的开发者——无论是物理
开发板（Milk-V、VisionFive 2、Sophgo SG2042）还是 QEMU 模拟环境中——只能
依赖系统包管理器（apt、dnf），无法获得 conda 提供的可复现、按项目隔离的
环境管理能力。对依赖版本一致性对可复现性至关重要的 AI 工作负载而言，
这一缺口尤为突出。

### Pixi 的出现

Pixi 由 prefix.dev 开发，是一款基于 conda 生态构建的跨平台包管理与项目
管理工具。它融合了 conda 的包解析能力和类似 npm run、make 的任务驱动工作流系统。
2025 年 6 月，prefix.dev 发布技术博客正式宣布支持 RISC-V 架构，并展示了在
Milk-V 硬件上运行 Pixi 的效果。本项目独立验证这些声明，评估 Pixi 在 RISC-V
上是否真正可用于生产级 AI 工作负载。

### 评估框架

我们设计了一个四维度的评估框架，而非仅仅确认 Pixi 能否安装和输出版本号：

1. **安装与核心功能。** Pixi 能否在 RISC-V 上本地安装而无需交叉编译？
   `pixi init`、`pixi run`、`pixi info` 等核心命令在模拟环境下是否行为正确？

2. **生态就绪度。** conda-forge 对 `linux-riscv64` 平台的包覆盖有多完整？
   哪些关键的 AI/ML 包可用，哪些缺失？

3. **真实 CV 工作负载。** 能否运行具有计算意义的计算机视觉任务——Lucas-Kanade
   光流跟踪和基于 ONNX 的 CNN 推理——并获得超过实时阈值的吞吐量？

4. **Pixi 的独特价值。** Pixi 的任务编排能提供哪些默认 Python 安装（pip + venv）
   难以复制的价值？这一问题通过多阶段 ML 管线 Demo（Demo P）具体回答。

计算机视觉验证涵盖两个对比范式：依赖手工特征和迭代优化的经典算法
（Lucas-Kanade 光流），以及测试平台执行深度学习算子图能力的学习模型
（ONNX CNN 推理）。两者共同提供 RISC-V 在视觉应用上当前能力的代表性画像。

---

## 实验环境

完整实验在软件模拟的 RISC-V 环境中进行。模拟引入了一定的性能损失，
但提供了可复现、零成本的平台用于功能验证和相对基准测试。

### 宿主机

| 组件 | 规格 |
|------|------|
| CPU | Intel Core i7-13700H（14 核 20 线程）|
| 内存 | 16 GB DDR5 |
| 硬盘 | 1 TB NVMe SSD |
| 操作系统 | Windows 11 Home China |
| 子系统 | WSL 2 + Ubuntu 24.04 |
| WSL 内存 | 约 15 GB 分配 |

### RISC-V 虚拟机

| 参数 | 值 |
|------|-----|
| 模拟器 | QEMU 8.2.2（qemu-system-riscv64）|
| 机器模型 | virt |
| CPU 架构 | rv64imafdch（4 虚拟核心）|
| 内存 | 4 GB |
| 系统镜像 | Ubuntu 24.04.4 LTS preinstalled-server-riscv64 |
| 内核 | Linux 6.17.0-14-generic |
| 固件 | OpenSBI v1.7 + U-Boot S-mode |
| 网络 | QEMU user-mode，端口转发 2222 到 22 |
| 磁盘 | 安装后约 12 GB 可用 |

### 软件栈

| 软件包 | 来源 | 版本 |
|--------|------|------|
| Python | Ubuntu APT | 3.12.3 |
| NumPy | Ubuntu APT | 1.26.4 |
| scikit-learn | Ubuntu APT | 1.4.1 |
| OpenCV | Ubuntu APT | 4.6.0 |
| ONNX | Ubuntu APT | 1.14.1 |
| Pillow | Ubuntu APT | 10.3.0 |
| Pixi | 官方二进制 | 0.73.0（riscv64gc）|

除 Pixi 本身外，所有软件包均通过 apt 而非 conda-forge 安装。
原因详见文末讨论部分。

---

## 项目结构

```
.
├── README.md                    # 英文说明
├── README_CN.md                 # 中文说明（本文件）
├── LICENSE                      # MIT 许可证
├── .gitignore
├── pixi.toml                     # Pixi 项目清单，定义所有任务
├── report/
│   ├── Pixi-RISC-V-报告.pdf      # 编译后的技术报告（5 页）
│   ├── Pixi-RISC-V-报告.tex      # LaTeX 源码（IEEE 双栏）
│   └── Pixi-RISC-V-实验报告.md    # 原始 Markdown 实验记录
├── figures/
│   ├── fig_pipeline.pdf         # 图 1：实验管线概览
│   ├── fig_flow.pdf             # 图 2：光流轨迹跟踪结果
│   ├── fig_dnn.pdf              # 图 3：DNN 推理耗时分布
│   └── fig_bench.pdf            # 图 4：性能基准汇总
├── data/
│   └── trajectory_data.json     # 角点轨迹原始数据（120 帧）
└── src/
    ├── demo_optical_flow.py     # Lucas-Kanade 光流 Demo
    ├── demo_dnn_inference.py    # ONNX CNN 分类 Demo
    ├── demo_pixi_ml_pipeline.py # Pixi 任务编排 ML 管线 Demo
    └── benchmark.py             # 完整基准测试套件
```

---

## 核心发现

### 1. Pixi 提供真正的原生 RISC-V 支持

官方安装脚本（`pixi.sh/install.sh`）通过 `uname -m` 自动检测 RISC-V
架构，从 GitHub Release 直接下载正确的 `riscv64gc` 二进制压缩包——无需
设置环境变量、无需手动拼接下载 URL、无需任何交叉编译工具链。`file` 命令
确认二进制为 UCB RISC-V 的 ELF 64 位 LSB pie 可执行文件，含 RVC 压缩指令
扩展（`rv64imafdch`）和双精度浮点 ABI。

核心功能在 `linux-riscv64` 上均正确工作：`pixi init` 创建项目骨架，
`pixi run` 分发任务，`pixi info` 报告准确的平台诊断信息，
`pixi task list` 列出 pixi.toml 中定义的所有任务。清单文件的解析和任务
分发行为与 x86-64 体验完全一致。

这一发现的意义在于：Pixi 是首个提供开箱即用、一等公民 RISC-V 支持的
conda 生态工具。对于构建面向 RISC-V 的跨平台 AI 工具的团队而言，
Pixi 提供了一个此前缺失的统一工作流层。

### 2. Conda-forge 在 RISC-V 上基本不可用

这是主要的制约因素。`pixi add python` 失败，错误信息为 "No candidates
were found for python * on linux-riscv64"。这不是 Pixi 的缺陷，而是反映
了 conda-forge 当前构建基础设施的状态——其构建目标包括 `linux-64`、`osx-64`、
`osx-arm64`、`win-64`、`linux-aarch64` 和 `linux-ppc64le`，但不含
`linux-riscv64`。RISC-V 目标在 conda-forge 文档中被列为实验性，不到 0.1%
的包有 `linux-riscv64` 构建。

所有主流 AI/ML 包均缺失 RISC-V 的 conda-forge 构建：Python、NumPy、
scikit-learn、OpenCV、PyTorch、TensorFlow、JAX。因此，Pixi 的包管理功能
（`pixi add`、`pixi install`）目前在 RISC-V 上无法使用，但其任务系统
完全独立于 conda 包可用性，仍然可用。

这一发现最有可能率先过时——随着 RISC-V 硬件的普及和 CI/CD 提供商
（GitHub Actions、GitLab CI）提供 RISC-V 运行器，conda-forge 将最终
为核心包引导 `linux-riscv64` 构建。

### 3. Ubuntu APT 提供了出人意料的完整 RISC-V 包生态

与 conda-forge 形成鲜明对比的是，Ubuntu 24.04 Server for RISC-V 直接
发行了几乎所有传统机器学习和计算机视觉开发所需的预编译二进制包。以下
软件均可通过 `apt install` 获取：

- NumPy 1.26.4、SciPy 1.11.4
- scikit-learn 1.4.1
- OpenCV 4.6.0（含 DNN 模块）
- ONNX Python 库 1.14.1
- Pillow 10.3.0（PIL 分支）
- mlpack 4.4.0（C++ ML 库）

仅深度学习框架（PyTorch、TensorFlow、JAX）在两个来源中均缺失——这是上游
构建基础设施的限制，而非 Ubuntu 打包的问题。

这使得混合策略可行：使用 apt 安装系统包作为依赖，使用 Pixi 的任务系统
编排工作流。pixi.toml 文件定义声明式任务和依赖链，底层 Python 包来自系统。
这种方式在包管理层不可用时，仍然保留了 Pixi 的核心价值。

### 4. Pixi 任务系统是当前 RISC-V 上的核心价值

既然需要从 apt 安装包，一个自然的问题是：Pixi 相比裸 Python 安装究竟
提供了什么额外价值？答案在于任务编排。

带有声明式任务定义和 `depends-on` 依赖链的 pixi.toml 文件，以跨平台、
自文档化的形式替代了临时编写的 Shell 脚本和 Makefile。ML 管线 Demo
（下文 Demo P）具体验证了这一点：三个独立的 Python 阶段（预处理、训练、
评估）通过依赖链串联，使得 `pixi run full-pipeline` 一条命令按序执行全部
阶段，并具备清晰的错误传播。任一阶段失败（数据缺失、训练不收敛、评估崩溃），
Pixi 立即停止而非以损坏的中间状态继续执行。

在默认 Python 环境下，达到同样效果需要以下之一：

- 手动顺序执行（容易遗漏步骤或搞错顺序）
- 手写 Shell 脚本（依赖 Bash，缺乏 `depends-on` 语义）
- Makefile（语法不直观，行为受平台影响）
- README 说明（不可避免会与实际用法脱节）

pixi.toml 同时充当文档和可执行的管线定义——这是标准 Python 工具链不具备
的能力。项目清单中的其他任务（`optical-flow`、`dnn-inference`、
`benchmark`、`check-setup`）展示了 Pixi 如何将多种工作负载统一到一个
版本控制的接口下。

### 5. 计算机视觉推理在 RISC-V 上实际可用

两项 CV Demo 即使在 QEMU 用户模式模拟下也远超实时处理阈值，而 QEMU
模拟对浮点工作负载引入约 5 至 10 倍的性能损失：

- Lucas-Kanade 光流在 640 乘 480 分辨率下达到 279 FPS，12 个
  Shi-Tomasi 角点在 119 个帧对间保持活跃跟踪。一次性角点检测耗时 130 毫秒，
  逐帧跟踪平均 3.39 毫秒。

- ONNX CNN 推理在 2 卷积网络上（28 乘 28 灰度输入，10 类输出，约 9100 个
  参数）达到 880 张/秒，中位数延迟 1.08 毫秒。全部六类算子（Conv2D、ReLU、
  MaxPool、Flatten、Gemm、Softmax）在 RISC-V 后端正正确执行。

- NumPy float32 矩阵乘法在 64 倍问题规模范围（100 乘 100 至 800 乘 800）内
  维持约 0.3 GFLOPS 的稳定值，表明 RISC-V 浮点流水线具有良好的可扩展性，
  模拟开销在不同工作负载规模间大致恒定。

核心洞察：RISC-V 已经能够作为中等复杂度视觉推理任务的推理平台。物理硬件
（Sophgo SG2042、SpacemiT K1）将提供成比例更高的吞吐量，基于估算的模拟
损失因子，预期光流可达约 1500 至 3000 FPS，DNN 推理可达约 4000 至 9000 张/秒。

---

## 快速开始

### 前置条件

需要一个 RISC-V 环境，可以是物理开发板（Milk-V、VisionFive 2、Sophgo SG2042、
SpacemiT K1 等）或 QEMU 模拟虚拟机。以下步骤假设 Ubuntu 24.04 RISC-V 系统，
Python 3.12 以上已预装。

如需从零搭建 QEMU RISC-V 虚拟机，主要步骤为：(1) 从 ubuntu.com/download/risc-v
下载 Ubuntu 24.04 preinstalled-server-riscv64 镜像；(2) 解压 .img.xz 文件；
(3) 在宿主机上安装 QEMU 8.2 以上版本；(4) 启动命令：

```bash
qemu-system-riscv64 \
  -machine virt -cpu rv64imafdch -smp 4 -m 4G \
  -bios /path/to/fw_dynamic.bin \
  -drive file=ubuntu-24.04-preinstalled-server-riscv64.img,format=raw,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::2222-:22 \
  -device virtio-net-device,netdev=net0 \
  -nographic
```

本项目的 VM 使用了实验环境部分文档化的配置。启动后可通过 localhost:2222
以默认 ubuntu 用户 SSH 登录。

### 1. 安装 Pixi

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

验证安装：

```bash
export PATH="$HOME/.pixi/bin:$PATH"
pixi --version      # 应输出 0.73.0 及以上
pixi info           # 应输出 platform: linux-riscv64
```

### 2. 安装系统依赖

由于 conda-forge 缺少 RISC-V 包，所有 Python 库通过 APT 安装：

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-numpy \
    python3-opencv python3-sklearn python3-onnx python3-pillow
```

### 3. 克隆本仓库

```bash
git clone https://github.com/echobird233/pixi-riscv-vision-validation.git
cd pixi-riscv-vision-validation
```

### 4. 查看可用的 Pixi 任务

项目的 pixi.toml 文件定义了所有可用任务：

```bash
pixi task list
```

预期输出：`preprocess`、`train`、`evaluate`、`full-pipeline`、
`optical-flow`、`dnn-inference`、`benchmark`、`check-setup`。

### 5. 运行 Pixi 编排的 ML 管线（核心 Demo）

此 Demo 展示 Pixi 相比默认 Python 环境的核心优势。一条命令串联三个 ML 阶段：

```bash
pixi run full-pipeline
```

预期输出：加载 scikit-learn 手写数字数据集（1797 个样本，8 乘 8 灰度图像，
10 类），SVM 经 5 折网格搜索 16 组 C、gamma 超参数组合训练，测试准确率约
99%，混淆矩阵图保存为 PDF 到 /tmp/pixi_pipeline_confusion.pdf。

各阶段也可独立运行，便于调试和增量开发：

```bash
pixi run preprocess   # 加载数据、归一化、划分数据集
pixi run train        # SVM 网格搜索训练
pixi run evaluate     # 测试集评估与可视化
```

### 6. 运行光流 Demo

```bash
pixi run optical-flow
```

或直接执行：`python3 src/demo_optical_flow.py`

预期输出：生成 120 帧 640 乘 480 合成视频，首帧检测到 12 个 Shi-Tomasi
角点，Lucas-Kanade 金字塔跟踪跨越全部 119 个帧对，打印逐帧耗时统计，
结果图保存至 /tmp/optical_flow_result.png。

### 7. 运行 DNN 推理 Demo

```bash
pixi run dnn-inference
```

预期输出：通过 ONNX helper API 程序化构建 2 卷积 CNN 模型（约 9100 个参数，
37 KB），以 OpenCV DNN 加载并对随机 28 乘 28 输入执行 20 次推理。打印每次
推理耗时和聚合统计（均值、中位数、标准差、P95、吞吐量）。

### 8. 运行完整基准测试

```bash
pixi run benchmark
```

此脚本复现技术报告中的所有性能数据：光流逐帧耗时分布、DNN 推理 20 次后预热
延迟，以及五种矩阵尺寸（100 乘 100 至 800 乘 800）的 NumPy float32 矩阵
乘法及 GFLOPS 推导。

### 常见问题

- **"pixi: command not found"**：确认 `$HOME/.pixi/bin` 在 PATH 中。
  将 `export PATH="$HOME/.pixi/bin:$PATH"` 加入 `~/.bashrc`。
- **"No candidates were found for * on linux-riscv64"**：这是预期行为。
  使用 apt 安装包，Pixi 仅用于任务编排。
- **OpenCV 导入错误**：确保 `python3-opencv` 从 APT 安装。避免与 pip
  安装的 OpenCV 变体混用。
- **matplotlib 后端错误**：在无头 RISC-V VM 上，matplotlib 默认使用 Agg
  后端，可用于文件输出。如遇显示错误，设置 `export MPLBACKEND=Agg`。

---

## Demo 说明

### Demo P：Pixi 任务编排多阶段机器学习管线

**设计动机。** 本 Demo 直接回答核心问题：Pixi 能做哪些默认 Python 环境难以
做到的事？多阶段 ML 工作流通常需要 Shell 脚本、Makefile 或手动顺序执行来串联
数据预处理、模型训练和评估。Pixi 的任务系统用一个声明式文件替代了所有这些。

**管线。** 三个可独立运行的阶段，均为同一个 Python 脚本的子命令：

1. `pixi run preprocess`：加载 scikit-learn 手写数字数据集（1797 个样本，
   8 乘 8 灰度图像，10 类），像素值归一化到 [0,1]，80/20 分层划分训练/测试集，
   持久化到磁盘。

2. `pixi run train`：RBF 核 SVM 分类器，5 折网格搜索 16 组 C、gamma 超参数
   组合。最优模型序列化保存供评估阶段调用。VM 上约 2.5 秒完成训练。

3. `pixi run evaluate`：加载模型，在测试集上预测，生成三个输出物——JSON
   分类报告（含逐类精确率、召回率、F1 分数）、混淆矩阵图（PDF）和逐样本
   推理耗时。

统一入口为 `pixi run full-pipeline`，该任务将 preprocess、train、evaluate
声明为依赖（`depends-on`）。Pixi 解析依赖图并按序执行。任一阶段失败，
Pixi 立即停止并报错，不会产生静默的部分结果或数据污染。

**与传统方式的对比：**

| 维度 | 默认 Python 环境 | Pixi 方案 |
|------|----------------|----------|
| 管线定义方式 | Shell 脚本、Makefile 或 README 说明 | pixi.toml 任务 + depends-on 依赖链 |
| 跨平台执行 | `#!/bin/bash` 不可跨平台 | 相同 `pixi run` 命令，所有平台通用 |
| 文档与实现一致性 | README 易与实际脚本脱节 | pixi.toml 是唯一真源 |
| 错误处理 | 不加 `set -e` 则遇错继续执行 | Pixi 默认遇错即停 |
| 新开发者上手 | 阅读 README，寻找脚本，猜测执行顺序 | `pixi run full-pipeline` 一条命令 |

**结果。** 在上述 RISC-V QEMU 虚拟机上，完整管线约 4.5 秒完成。SVM 在数字
分类任务上达到约 99% 的测试准确率。所有中间产物写入 `/tmp/pixi-pipeline-data`
供检查。同一 pixi.toml 在 x86-64 和 RISC-V 上无需修改即可工作——
这是跨平台工作流可复现的核心优势。

### Demo C：Lucas-Kanade 光流轨迹跟踪

**算法。** 首帧使用 Shi-Tomasi 角点检测识别高质量特征点——即在两个空间
梯度方向上均具有显著特征值的图像区域。随后 Lucas-Kanade 金字塔光流在
三层图像金字塔上以由粗到精的迭代搜索跟踪这些角点。

**合成场景。** 生成 120 帧 640 乘 480 的视频，四个圆形目标以不同速度运动。
目标碰到画面边界会反弹以保持在序列中可见。受控场景消除了光照变化和运动模糊
等真实场景干扰，使基准测试能够聚焦于算法吞吐量本身。

**参数。** Shi-Tomasi 质量水平 0.01，最小角点间距 20 像素，最大角点数 30。
LK 搜索窗口 21 乘 21，金字塔 3 层，终止条件为 30 次迭代或 0.01 epsilon。

**结果。** 检测到 12 个角点，全部在 119 次跟踪迭代中保持活跃，无丢失或显著
漂移。逐帧跟踪平均 3.39 毫秒（中位数 3.39 毫秒，标准差 0.97 毫秒，P95 4.38
毫秒），有效吞吐量 279 FPS。首帧 Shi-Tomasi 一次性检测耗时 130 毫秒。

### Demo F：ONNX CNN 图像分类

**动机。** PyTorch 和 TensorFlow 不提供 RISC-V 二进制发行版，无法通过常规
深度学习框架训练或导出模型。本 Demo 展示了替代路径：使用 ONNX helper API
以程序化方式构造模型图，序列化为标准 ONNX 交换格式，通过 OpenCV DNN 模块加载
执行推理——完全不依赖任何深度学习框架。

**网络架构。** 轻量级双层卷积神经网络，28 乘 28 单通道输入，10 类输出：

```
Input (1x28x28)
  -> Conv2D(1->8, 3x3, pad=1) -> ReLU -> MaxPool(2x2, s=2)  # 8x14x14
  -> Conv2D(8->16, 3x3, pad=1) -> ReLU -> MaxPool(2x2, s=2) # 16x7x7
  -> Flatten -> Gemm(784->10) -> Softmax                      # 10
```

模型约含 9100 个参数，导出为 37 KB 的 ONNX 文件（算子集版本 11）。
所有权重为随机初始化，本 Demo 验证的是推理管线的正确性和吞吐量，而非
分类精度。

**结果。** 经 3 次预热消除后端编译开销后，20 次推理中位数延迟 1.08 毫秒
（均值 1.14 毫秒，标准差 0.34 毫秒，P95 1.83 毫秒），折合吞吐量每秒约 880 张。
六类算子——Conv2D、ReLU、MaxPool、Flatten、Gemm 和 Softmax——均在 RISC-V
后端正正确执行。

---

## 性能数据

所有测量数据均在上文所述 QEMU RISC-V 虚拟机中采集。模拟对浮点工作负载引入
约 5 至 10 倍的性能损失，因此以下数据应理解为保守的下限估计。

### 矩阵乘法（NumPy float32）

| 矩阵尺寸 | 平均耗时 | 中位数 | GFLOPS |
|----------|----------|--------|--------|
| 100 x 100 | 6.68 ms | 6.65 ms | 0.299 |
| 200 x 200 | 52.69 ms | 52.99 ms | 0.304 |
| 300 x 300 | 176.32 ms | 175.68 ms | 0.306 |
| 500 x 500 | 816.08 ms | 815.82 ms | 0.306 |
| 800 x 800 | 3187.93 ms | 3288.41 ms | 0.321 |

GFLOPS 在 64 倍的问题规模范围内保持约 0.3 的稳定值，表明 RISC-V 浮点
流水线具有良好的可扩展性，模拟开销在不同工作负载规模间大致恒定。

### 光流跟踪

| 指标 | 数值 |
|------|------|
| 帧分辨率 | 640 x 480 |
| 总帧数 | 120 |
| 检测角点数 | 12 |
| 保持角点数 | 12（100%）|
| Shi-Tomasi 检测 | 130.47 毫秒（一次性）|
| LK 单帧均值 | 3.39 毫秒 |
| LK 单帧中位数 | 3.39 毫秒 |
| LK 单帧标准差 | 0.967 毫秒 |
| LK 单帧 P95 | 4.38 毫秒 |
| LK 单帧最大值 | 12.82 毫秒 |
| 有效帧率 | 279 FPS |

### DNN 推理

| 指标 | 数值 |
|------|------|
| 模型大小 | 37,061 字节 |
| ONNX 算子集版本 | 11 |
| DNN 层数 | 11 |
| 测试次数（预热后）| 20 |
| 平均延迟 | 1.14 毫秒 |
| 中位数延迟 | 1.08 毫秒 |
| 标准差 | 0.340 毫秒 |
| 最小延迟 | 0.84 毫秒 |
| 最大延迟 | 2.25 毫秒 |
| P95 延迟 | 1.83 毫秒 |
| 吞吐量 | 880 张/秒 |

---

## 讨论与局限

### 为什么使用系统包而非 conda？

使用 apt 安装 Python 库是出于必要性而非偏好。Conda-forge 当前为
`linux-64`（x86-64）、`osx-64`、`osx-arm64`、`win-64`、`linux-aarch64`
和 `linux-ppc64le` 构建包，但不包含 `linux-riscv64`。RISC-V 目标在
conda-forge 文档中被列为实验性，不到 0.1% 的包有 RISC-V 构建。

这一状况将随着 RISC-V 硬件的普及和 CI/CD 提供商（GitHub Actions、GitLab CI）
提供 RISC-V 运行器而改善。在此之前，推荐策略是通过 apt 安装系统包作为依赖，
使用 Pixi 的任务系统而非包管理功能来编排工作流。pixi.toml 文件通过声明式
任务定义和跨平台配置仍然提供价值——即使底层包来自系统而非 conda。

### 模拟与物理硬件

本报告所有基准测试均在 QEMU 用户模式模拟下采集，该模式在运行时将 RISC-V
客户指令翻译为 x86-64 主机指令。这一翻译层对计算密集型工作负载引入约 5 至
10 倍的性能损失。因此，此处报告的绝对 GFLOPS 和 FPS 数值应视为保守估计。
在物理 RISC-V 芯片上（Sophgo SG2042：64 核 2.0 GHz；SpacemiT K1：8 核 1.6 GHz），
预期吞吐量将成比例提高。

然而，相对比较——如 GFLOPS 随矩阵大小的稳定性以及光流与 DNN 的性能比率——
预期在模拟和物理环境中均成立，因为模拟开销在不同工作负载类型间大致均匀。

### 当前 RISC-V 上不可行的事项

**模型训练。** ONNX 推理可行，但在 RISC-V 上训练深度学习模型仍然不切实际。
PyTorch 和 TensorFlow 无 RISC-V 二进制发行版，在 QEMU 虚拟机中从源码编译
任一框架将耗费数天至数周。在可预见的未来，RISC-V 将仅作为深度学习的推理平台，
模型在 x86-64 或 ARM64 上训练后通过 ONNX 等交换格式部署。

**GPU 加速。** 目前无主要 GPU 厂商提供 RISC-V 兼容的驱动或库。RISC-V 矢量
扩展（RVV）可能最终为矩阵运算提供片上加速，但软件支持尚处萌芽阶段。

**大语言模型。** 即使使用优化的推理运行时，在 4 GB QEMU 虚拟机上运行数十亿
参数的模型不具备现实可行性。在 RISC-V 上测试 LLM 推理至少需要 8 至 16 GB
内存的物理开发板和量化模型格式。

---

## 未来工作

若干方向可扩展本验证工作：

- **物理硬件基准测试。** 在 Milk-V Jupiter、VisionFive 2 或 Sophgo SG2042
  开发板上重跑相同基准套件，量化 QEMU 模拟开销并建立真实世界性能基线。

- **RISC-V 优化的 ONNX Runtime。** 测试 ONNX Runtime 是否可利用 RISC-V
  矢量扩展（RVV）进行加速推理，并与 OpenCV DNN 对比吞吐量。

- **多核扩展分析。** 当前基准测试使用单核 Python 脚本。评估光流和 DNN 推理
  如何随 RISC-V 核心数增加而扩展，为硬件资源配置提供依据。

- **真实数据集评估。** 用标准基准（跟踪用 KITTI、MOTChallenge；分类用
  ImageNet、CIFAR-10）替代合成视频和随机噪声输入，验证算法正确性在受控
  测试条件之外是否仍然成立。

- **Conda-forge 引导。** 一旦 conda-forge CI 支持 RISC-V 运行器，为核心包
  （Python、NumPy、OpenCV）贡献构建配方以加速生态发展。

---

## 参考资料

- [prefix.dev -- Pixi on RISC-V](https://prefix.dev/blog/pixi-on-riscv)
- [Pixi 官方文档](https://pixi.sh/latest/)
- [QEMU RISC-V 系统模拟](https://www.qemu.org/docs/master/system/riscv/)
- [Ubuntu RISC-V 镜像](https://ubuntu.com/download/risc-v)
- [OpenCV DNN 模块](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)
- [ONNX 规范](https://github.com/onnx/onnx/blob/main/docs/IR.md)
- [Lucas-Kanade 20 年：统一框架](https://link.springer.com/article/10.1023/B:VISI.0000029098.88989.8f)

---

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE)。
