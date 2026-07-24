# Pixi RISC-V 支持验证与计算机视觉应用

[![PDF 报告](https://img.shields.io/badge/报告-PDF-red)](report/Pixi-RISC-V-报告.pdf)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[English Version](README.md)

在 QEMU 模拟的 RISC-V 架构上对 Pixi 包管理器进行系统性技术验证，
并运行基于 OpenCV 的计算机视觉工作负载，评估 RISC-V 平台在 AI 推理任务上的实际能力。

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

Python 生态在人工智能领域占据核心地位，而 Anaconda 长期作为其最重要的发行版之一。
然而，Anaconda 官方至今未提供对 RISC-V 指令集架构的支持。
对于日益壮大的 RISC-V 社区而言，无论是在 Milk-V、VisionFive 2 等物理开发板上，
还是在 QEMU 模拟环境中，开发者都缺乏一流的包管理体验。

Pixi 是由 prefix.dev 开发的一款基于 conda 生态的跨平台包管理和项目管理工具。
2025 年 6 月，prefix.dev 发布技术博客正式宣布支持 RISC-V 架构，
并展示了在 Milk-V 硬件上运行 Pixi 的效果。这一宣布提出了一个核心问题：
Pixi 在 RISC-V 上的支持是真正可用于生产的，还是仅停留在实验阶段？

本项目通过系统性的实证验证来回答这一问题。我们设计了一个多维度的评估框架：

1. **安装与核心功能。** Pixi 能否在 RISC-V 上本地安装而无需交叉编译？
   `pixi init`、`pixi run`、`pixi info` 等命令是否行为正确？

2. **生态就绪度。** conda-forge 对 `linux-riscv64` 平台的包覆盖有多完整？
   哪些关键的 AI/ML 包可用，哪些缺失？

3. **真实 CV 工作负载。** 能否运行具有计算意义的计算机视觉任务——光流跟踪和
   卷积神经网络推理——并获得可用的性能？

4. **实践建议。** 基于 RISC-V 软件生态的当前状态，开发者应采用何种最优策略
   来使用 Pixi？

计算机视觉验证特意涵盖了两个对比范式：依赖手工特征和迭代优化的经典算法，
以及测试平台执行深度学习算子图能力的学习模型。两者共同提供了 RISC-V
在视觉应用上的代表性能力画像。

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
├── report/
│   ├── Pixi-RISC-V-报告.pdf      # 编译后的技术报告（5 页）
│   ├── Pixi-RISC-V-报告.tex      # LaTeX 源码（IEEE 双栏）
│   └── Pixi-RISC-V-实验报告.md    # 原始 Markdown 实验记录
├── figures/
│   ├── fig_pipeline.pdf         # 图 1：实验管线概览
│   ├── fig_flow.pdf             # 图 2：光流轨迹跟踪结果
│   ├── fig_dnn.pdf              # 图 3：DNN 推理耗时分布
│   └── fig_bench.pdf            # 图 4：性能基准汇总
├── pixi.toml                     # Pixi 项目清单，定义所有任务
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

官方安装脚本自动识别 RISC-V 架构，从 GitHub Release 下载正确的
`riscv64gc` 二进制压缩包。`file` 命令确认二进制为 UCB RISC-V 的 ELF 64 位
可执行文件，含 RVC 压缩指令扩展和双精度浮点 ABI。无需任何交叉编译工具链。

Pixi 的核心功能——项目初始化、任务执行和平台诊断——在 `linux-riscv64`
上均正确工作。`pixi.toml` 配置文件的解析和任务分发与 x86-64 体验完全一致。

### 2. Conda-forge 在 RISC-V 上基本不可用

`pixi add python` 命令失败，错误信息为 "No candidates were found for
python * on linux-riscv64"。这不是 Pixi 的缺陷，而是反映了 conda-forge
构建基础设施对 RISC-V 目标的当前状态。所有主流 AI/ML 包——Python、NumPy、
scikit-learn、OpenCV、PyTorch、TensorFlow、JAX——在 conda-forge 上均缺失
`linux-riscv64` 构建。因此，Pixi 的包管理功能目前在 RISC-V 上无法使用，
但其任务系统独立于 conda 包可用性，仍然完全可用。

### 3. Ubuntu APT 提供了出人意料的完整 RISC-V 包生态

与 conda-forge 形成对比的是，Ubuntu 24.04 for RISC-V 直接发行了
几乎所有传统机器学习和计算机视觉开发所需的编译好的二进制包。
NumPy 1.26.4、scikit-learn 1.4.1、OpenCV 4.6.0、ONNX 1.14.1、
Pillow 10.3.0、mlpack 4.4.0 均可通过 apt install 获取。
仅深度学习框架（PyTorch、TensorFlow）在两个来源中均缺失。
这使得混合策略可行：使用 apt 安装依赖，Pixi 的任务系统管理工作流。

### 4. Pixi 任务系统是当前 RISC-V 上的核心价值

虽然 conda-forge 包不可用导致 Pixi 的包管理功能暂时无法在 RISC-V 上使用，
但其任务编排系统提供了远超默认 Python 环境的价值。通过 pixi.toml 中声明式
任务定义和依赖链，Pixi 替代了临时编写的 Shell 脚本和 Makefile，提供了
跨平台、自文档化的工作流定义。

这一点由 ML 管线 Demo（下文 Demo P）具体验证：三个独立的 Python 阶段（预处理、
训练、评估）通过 Pixi 任务依赖链串联起来，只需 pixi run full-pipeline
一条命令即可按序执行，并具备清晰的错误传播。在默认 Python 环境下，达到同样
效果需要手动顺序执行（易出错）、手写 Shell 脚本（平台相关）或编写 Makefile
（多数 ML 从业者不熟悉其语法）。pixi.toml 既是文档又是可执行的管线定义，
这一能力是标准 Python 工具链所不具备的。

### 5. 计算机视觉推理在 RISC-V 上实际可用

两项 CV Demo 即使在 QEMU 模拟环境下也远超实时处理阈值。
Lucas-Kanade 光流在 640 乘以 480 分辨率下达到 279 FPS，
DNN 推理在 28 乘以 28 CNN 上达到每秒 880 张。
这些结果表明 RISC-V 目前已能处理中等复杂度的视觉推理工作负载，
真实硬件上的性能将显著更高。

---

## 快速开始

### 前置条件

需要一个 RISC-V 环境，可以是物理开发板（Milk-V、VisionFive 2、K3 等）
或本项目使用的 QEMU 模拟虚拟机。以下步骤假设 Ubuntu 24.04 RISC-V 系统。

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
cd pixi-riscv
```

### 4. 查看可用的 Pixi 任务

项目的 pixi.toml 文件定义了所有可用任务：

```bash
pixi task list
```

预期输出：`preprocess`、`train`、`evaluate`、`full-pipeline`、
`optical-flow`、`dnn-inference`、`benchmark`、`check-setup`。

### 5. 运行 Pixi 编排的 ML 管线（核心 Demo）

这是展示 Pixi 相比默认 Python 环境核心优势的 Demo。
一条命令串联三个 ML 阶段：

```bash
pixi run full-pipeline
```

预期输出：加载手写数字数据集（1797 样本），SVM 网格搜索训练
（16 组参数组合乘 5 折交叉验证），测试准确率约 99%，输出混淆矩阵 PDF。

各阶段也可独立运行：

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

预期输出：生成 120 帧合成视频，检测到 12 个 Shi-Tomasi 角点，
Lucas-Kanade 跟踪运行 119 个帧对。结果图像保存至 `/tmp/optical_flow_result.png`。

### 7. 运行 DNN 推理 Demo

```bash
pixi run dnn-inference
```

预期输出：程序化构建一个 2 层 CNN ONNX 模型，OpenCV DNN 加载后进行 20 次推理，
打印每次耗时和聚合统计。

### 8. 运行完整基准测试

```bash
pixi run benchmark
```

预期输出：光流、DNN 推理和五种矩阵尺寸的详细耗时统计。
技术报告中的所有性能数据均由此脚本生成。

---

## Demo 说明

### Demo P：Pixi 任务编排多阶段机器学习管线

**设计动机。** 本 Demo 直接回答核心问题：Pixi 能做哪些默认 Python 环境难以做到的事？
多阶段 ML 工作流通常需要 Shell 脚本、Makefile 或手动顺序执行来串联数据预处理、
模型训练和评估。Pixi 的任务系统用一个声明式文件替代了所有这些。

**管线。** 三个可独立运行的阶段，均为同一 Python 脚本的子命令：

1. `pixi run preprocess`：加载 scikit-learn 手写数字数据集（1797 个样本，
   8 乘 8 灰度图像，10 类），像素值归一化到 [0,1]，80/20 分层划分训练/测试集，
   持久化到磁盘。

2. `pixi run train`：RBF 核 SVM 分类器，5 折网格搜索 16 组 C、gamma 超参数组合。
   最优模型序列化保存供评估阶段调用。

3. `pixi run evaluate`：加载模型，在测试集上预测，生成三个输出物：JSON
   分类报告（含逐类精确率、召回率、F1 分数）、混淆矩阵图 PDF、逐样本推理耗时。

统一入口为 `pixi run full-pipeline`，该任务将 preprocess、train、evaluate
声明为依赖。Pixi 解析依赖图并按序执行。任一阶段失败，Pixi 立即停止并报错，
不会产生静默的部分结果或数据污染。

**与传统方式的对比：**

| 维度 | 默认 Python 环境 | Pixi 方案 |
|------|----------------|----------|
| 管线定义方式 | Shell 脚本、Makefile 或 README 说明 | pixi.toml 任务 + depends-on 依赖链 |
| 跨平台执行 | `#!/bin/bash` 不可跨平台 | 相同 `pixi run` 命令，所有平台通用 |
| 文档与实现一致性 | README 易与实际脚本脱节 | pixi.toml 是唯一真源 |
| 错误处理 | 不加 `set -e` 则遇错继续执行 | Pixi 默认遇错即停 |
| 新开发者上手 | 阅读 README，寻找脚本，猜测执行顺序 | `pixi run full-pipeline` 一条命令 |

**结果。** 在上述 RISC-V QEMU 虚拟机上，完整管线约 4.5 秒完成。SVM 在数字分类
任务上达到约 99% 的测试准确率。所有中间产物写入 /tmp/pixi-pipeline-data 供检查。

### Demo C：Lucas-Kanade 光流轨迹跟踪

**算法。** 首帧使用 Shi-Tomasi 角点检测识别高质量特征点——即在两个空间梯度方向
上均具有显著特征值的图像区域。随后 Lucas-Kanade 金字塔光流在三层图像金字塔上
以由粗到精的迭代搜索跟踪这些角点。

**合成场景。** 生成 120 帧 640 乘以 480 的视频，四个圆形目标以不同速度运动。
目标碰到画面边界会反弹以保持在序列中可见。受控场景消除了光照变化和运动模糊等
真实场景干扰，使基准测试能够聚焦于算法吞吐量本身。

**参数。** Shi-Tomasi 质量水平 0.01，最小角点间距 20 像素，最大角点数 30。
LK 搜索窗口 21 乘以 21，金字塔 3 层，终止条件为 30 次迭代或 0.01 epsilon。

**结果。** 检测到 12 个角点，全部在 119 次跟踪迭代中保持活跃，无丢失或显著漂移。
单帧跟踪平均 3.39 毫秒（中位数 3.39 毫秒，标准差 0.97 毫秒，P95 4.38 毫秒），
有效吞吐量 279 FPS。首帧 Shi-Tomasi 一次性检测耗时 130 毫秒。

### Demo F：ONNX CNN 图像分类

**动机。** PyTorch 和 TensorFlow 不提供 RISC-V 二进制发行版，无法通过常规
深度学习框架训练或导出模型。本 Demo 展示了替代路径：使用 ONNX helper API
以程序化方式构造模型图，序列化为标准 ONNX 交换格式，通过 OpenCV DNN 模块加载
执行推理——完全不依赖任何深度学习框架。

**网络架构。** 轻量级双层卷积神经网络，28 乘以 28 单通道输入，10 类输出：

```
输入 (1x28x28)
  -> Conv2D(1->8, 3x3, pad=1) -> ReLU -> MaxPool(2x2, s=2)  # 8x14x14
  -> Conv2D(8->16, 3x3, pad=1) -> ReLU -> MaxPool(2x2, s=2) # 16x7x7
  -> Flatten -> Gemm(784->10) -> Softmax                      # 10
```

模型约含 9100 个参数，导出为 37 KB 的 ONNX 文件（算子集版本 11）。
所有权重为随机初始化，本 Demo 验证的是推理管线的正确性和吞吐量，而非分类精度。

**结果。** 经 3 次预热消除后端编译开销后，20 次推理中位数延迟 1.08 毫秒
（均值 1.14 毫秒，标准差 0.34 毫秒，P95 1.83 毫秒），折合吞吐量每秒约 880 张。
六类算子——Conv、ReLU、MaxPool、Flatten、Gemm 和 Softmax——均在 RISC-V 后端
上正确执行。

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

GFLOPS 在 64 倍的问题规模范围内保持约 0.3 的稳定值，表明 RISC-V 浮点流水线
具有良好的可扩展性，模拟开销大致恒定。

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
和 `linux-ppc64le` 构建包，但不包含 `linux-riscv64`。
RISC-V 目标在 conda-forge 文档中被列为实验性，不到 0.1\% 的包有 RISC-V 构建。

这一状况将随着 RISC-V 硬件的普及和 CI/CD 提供商提供 RISC-V 运行器而改善。
在此之前，推荐策略是通过 apt 安装系统包作为依赖，使用 Pixi 的任务系统
而非包管理功能来编排工作流。pixi.toml 文件通过声明式任务定义和跨平台配置
仍然能提供价值，即使底层包来自系统而非 conda。

### 模拟与物理硬件

本报告所有基准测试均在 QEMU 用户模式模拟下采集，该模式在运行时将 RISC-V
客户指令翻译为 x86-64 主机指令。这一翻译层对计算密集型工作负载引入约 5 至 10 倍
的性能损失。因此，此处报告的绝对 GFLOPS 和 FPS 数值应视为保守估计。
在物理 RISC-V 芯片上，如 Sophgo SG2042（64 核，2.0 GHz）或
SpacemiT K1（8 核，1.6 GHz），预期吞吐量将成比例提高。

然而，相对比较——如 GFLOPS 随矩阵大小的稳定性以及光流与 DNN 的性能比率——
预期在模拟和物理环境中均保持成立，因为模拟开销在不同工作负载类型间大致均匀。

### 当前 RISC-V 上不可行的事项

**模型训练。** ONNX 推理可行，但在 RISC-V 上训练深度学习模型仍然不切实际。
PyTorch 和 TensorFlow 无 RISC-V 二进制发行版，在 QEMU 虚拟机中从源码编译
任一框架将耗费数天至数周。在可预见的未来，RISC-V 将仅作为深度学习的推理平台，
模型在 x86-64 或 ARM64 上训练后通过 ONNX 等交换格式部署。

**GPU 加速。** 目前无主要 GPU 厂商提供 RISC-V 兼容的驱动或库。
RISC-V 矢量扩展可能最终为矩阵运算提供片上加速，但软件支持尚处萌芽阶段。

**大语言模型。** 即使使用优化的推理运行时，在 4 GB QEMU 虚拟机上运行
数十亿参数的模型不可行。在 RISC-V 上测试 LLM 推理需要至少 8 至 16 GB
内存的物理开发板和量化模型格式。

---

## 未来工作

若干方向可扩展本验证工作：

- **物理硬件基准测试。** 在 Milk-V Jupiter、VisionFive 2 或 Sophgo SG2042
  开发板上重跑相同基准套件，量化 QEMU 模拟开销并建立真实世界性能基线。
- **RISC-V 优化的 ONNX Runtime。** 测试 ONNX Runtime 是否能利用 RISC-V
  矢量扩展进行加速推理，并与 OpenCV DNN 对比吞吐量。
- **多核扩展分析。** 当前基准测试使用单核 Python 脚本。评估光流和 DNN 推理
  如何随 RISC-V 核心数增加而扩展，为硬件资源配置提供依据。
- **真实数据集评估。** 用标准基准（跟踪用 KITTI、MOTChallenge；分类用
  ImageNet、CIFAR-10）替代合成视频和随机噪声输入，验证算法正确性在受控
  测试条件之外是否仍然成立。
- **Conda-forge 引导。** 一旦 conda-forge CI 支持 RISC-V 运行器，
  为最关键的基础包贡献构建配方以加速生态发展。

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
