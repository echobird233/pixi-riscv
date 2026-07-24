# Pixi RISC-V 支持验证与计算机视觉应用

[![PDF Report](https://img.shields.io/badge/Report-PDF-red)](Pixi-RISC-V-报告.pdf)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

在 QEMU 模拟的 RISC-V 架构上验证 Pixi 包管理器的核心功能，并运行基于 OpenCV 的计算机视觉工作负载。

## 项目结构

```
.
├── Pixi-RISC-V-报告.tex    # LaTeX 源代码（IEEE 双栏格式）
├── Pixi-RISC-V-报告.pdf    # 编译后的技术报告
├── Pixi-RISC-V-实验报告.md  # 原始 Markdown 实验记录
├── fig_pipeline.pdf        # 图 1：实验管线概览
├── fig_flow.pdf            # 图 2：光流轨迹跟踪结果
├── fig_dnn.pdf             # 图 3：DNN 推理耗时分布
├── fig_bench.pdf           # 图 4：性能基准汇总
└── trajectory_data.json    # 光流跟踪原始轨迹数据
```

## 实验环境

| 组件 | 配置 |
|------|------|
| 宿主机 | Windows 11 + WSL 2 + Ubuntu 24.04 |
| 模拟器 | QEMU 8.2.2 (qemu-system-riscv64) |
| RISC-V CPU | rv64imafdch, 4 核, 4 GB 内存 |
| 系统镜像 | Ubuntu 24.04.4 LTS preinstalled-server-riscv64 |
| Pixi 版本 | 0.73.0 (riscv64gc 原生二进制) |
| Python | 3.12.3 |
| OpenCV | 4.6.0 |
| NumPy | 1.26.4 |

## 关键发现

1. **Pixi 原生支持 RISC-V**：官方提供 riscv64gc 预编译二进制，安装即用，无需交叉编译
2. **conda-forge 不可用**：linux-riscv64 平台包覆盖极低，Python 等基础包均缺失
3. **系统包 + Pixi 任务可行**：Ubuntu APT 提供了 NumPy、scikit-learn、OpenCV 等库的 RISC-V 二进制
4. **CV 推理性能可接受**：
   - 光流跟踪：3.39 ms/帧, 279 FPS (640×480)
   - DNN 推理：1.08 ms/张, 880 img/s (28×28 CNN)

## 编译报告

```bash
xelatex Pixi-RISC-V-报告.tex
xelatex Pixi-RISC-V-报告.tex  # 第二次以解析交叉引用
```

## 许可

MIT License
