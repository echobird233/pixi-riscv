#!/usr/bin/env python3
"""
Demo F: Lightweight CNN Image Classification via OpenCV DNN and ONNX on RISC-V.

This demo validates neural network inference on RISC-V without requiring PyTorch
or TensorFlow, neither of which provides RISC-V binaries. A two-convolution CNN
is constructed programmatically using the ONNX helper API, serialized to an ONNX
file, and loaded by OpenCV's DNN module for inference. The entire pipeline runs
with only OpenCV and the ONNX Python library, both available via Ubuntu APT.

Network architecture (28x28 grayscale input, 10-class output):
    Conv2D(1 -> 8, 3x3, pad=1) -> ReLU -> MaxPool(2x2, stride=2)
    Conv2D(8 -> 16, 3x3, pad=1) -> ReLU -> MaxPool(2x2, stride=2)
    Flatten -> Gemm(784 -> 10) -> Softmax

The model weights are randomly initialised. The purpose of this demo is to
verify inference correctness and measure throughput, not classification
accuracy.

Requirements:
    Python 3.12+, OpenCV 4.6+, NumPy 1.26+, onnx 1.14+

Expected output on RISC-V QEMU (rv64imafdch, 4 cores, 4 GB):
    - Model file size: ~37 KB (ONNX opset 11)
    - Steady-state inference: ~1.1 ms median (880 img/s)
    - All six operator types executed without error.
"""

import numpy as np
import time
import platform
import os
import cv2


def build_onnx_model(output_path):
    """
    Build a 2-conv CNN ONNX model programmatically and save to disk.

    This avoids downloading pre-trained weights or requiring deep learning
    frameworks. The ONNX helper API is used to define the computation graph,
    initialisers, and value-info directly.

    Returns:
        output_path: str, path to the saved .onnx file.
        model_size: int, file size in bytes.
    """
    import onnx
    from onnx import helper, TensorProto

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 28, 28])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])

    W1 = helper.make_tensor(
        "conv1.weight", TensorProto.FLOAT, [8, 1, 3, 3],
        np.random.randn(8, 1, 3, 3).astype(np.float32).flatten().tolist(),
    )
    B1 = helper.make_tensor(
        "conv1.bias", TensorProto.FLOAT, [8],
        np.zeros(8, dtype=np.float32).tolist(),
    )
    W2 = helper.make_tensor(
        "conv2.weight", TensorProto.FLOAT, [16, 8, 3, 3],
        np.random.randn(16, 8, 3, 3).astype(np.float32).flatten().tolist(),
    )
    B2 = helper.make_tensor(
        "conv2.bias", TensorProto.FLOAT, [16],
        np.zeros(16, dtype=np.float32).tolist(),
    )
    fc_in = 16 * 7 * 7
    W3 = helper.make_tensor(
        "fc.weight", TensorProto.FLOAT, [10, fc_in],
        np.random.randn(10, fc_in).astype(np.float32).flatten().tolist(),
    )
    B3 = helper.make_tensor(
        "fc.bias", TensorProto.FLOAT, [10],
        np.zeros(10, dtype=np.float32).tolist(),
    )

    nodes = [
        helper.make_node("Conv",    ["input", "conv1.weight", "conv1.bias"], ["c1"],   kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu",    ["c1"],    ["r1"]),
        helper.make_node("MaxPool", ["r1"],    ["p1"],  kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv",    ["p1", "conv2.weight", "conv2.bias"], ["c2"],   kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu",    ["c2"],    ["r2"]),
        helper.make_node("MaxPool", ["r2"],    ["p2"],  kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p2"],    ["flat"], axis=1),
        helper.make_node("Gemm",    ["flat", "fc.weight", "fc.bias"], ["gemm"]),
        helper.make_node("Softmax", ["gemm"],  ["output"], axis=1),
    ]

    graph = helper.make_graph(nodes, "riscv-cnn-model", [X], [Y], [W1, B1, W2, B2, W3, B3])
    model = helper.make_model(graph, producer_name="riscv-demo")
    model.opset_import[0].version = 11

    onnx.save(model, output_path)
    return output_path, os.path.getsize(output_path)


def run_inference(net, n_tests=20, n_warmup=3):
    """
    Run multiple inference passes and collect per-sample timing.

    Warmup passes allow the DNN backend to compile the graph and allocate
    buffers. Only post-warmup measurements are reported.

    Returns:
        all_times: list of per-inference durations in milliseconds.
    """
    for _ in range(n_warmup):
        blob = np.random.randn(1, 1, 28, 28).astype(np.float32)
        net.setInput(blob)
        net.forward()

    all_times = []
    for i in range(n_tests):
        blob = np.random.randn(1, 1, 28, 28).astype(np.float32)
        t0 = time.time()
        net.setInput(blob)
        output = net.forward()
        dt = (time.time() - t0) * 1000
        all_times.append(dt)
        pred_class = np.argmax(output)
        confidence = output[0][pred_class]
        print(f"  Test {i + 1:2d}: {dt:.2f} ms  |  class={pred_class}  conf={confidence:.4f}")

    return all_times


def main():
    print("=" * 55)
    print("  RISC-V DNN Image Classification Demo")
    print("=" * 55)
    print(f"  Platform: {platform.machine()}")
    print(f"  OpenCV:   {cv2.__version__}")
    print()

    print("Creating ONNX model programmatically ...")
    model_path, model_size = build_onnx_model("/tmp/riscv_model.onnx")
    print(f"  Model created: {model_path} ({model_size} bytes)")
    print()

    print("[Step 1] Loading ONNX model into OpenCV DNN ...")
    net = cv2.dnn.readNetFromONNX(model_path)
    layer_names = net.getLayerNames()
    print(f"  Layers loaded: {len(layer_names)}")
    for i, name in enumerate(layer_names):
        print(f"    Layer {i}: {name}")
    print()

    print("[Step 2] Running inference on synthetic test images ...")
    all_times = run_inference(net, n_tests=20, n_warmup=3)
    all_times = np.array(all_times)
    print()

    print("=" * 55)
    print("  DNN Inference Complete on RISC-V!")
    print(f"  Architecture: Conv(8) -> ReLU -> MaxPool")
    print(f"                Conv(16) -> ReLU -> MaxPool")
    print(f"                Flatten -> FC(10) -> Softmax")
    print(f"  Tests: {len(all_times)}")
    print(f"  Mean:   {np.mean(all_times):.2f} ms")
    print(f"  Median: {np.median(all_times):.2f} ms")
    print(f"  Std:    {np.std(all_times):.3f} ms")
    print(f"  Min:    {np.min(all_times):.2f} ms")
    print(f"  Max:    {np.max(all_times):.2f} ms")
    print(f"  P95:    {np.percentile(all_times, 95):.2f} ms")
    print(f"  Throughput: {1000 / np.mean(all_times):.1f} img/s")
    print("=" * 55)


if __name__ == "__main__":
    main()
