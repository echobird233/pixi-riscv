#!/usr/bin/env python3
"""
Comprehensive RISC-V CV benchmark suite covering three workload categories.

This script produces the detailed performance data used in the technical
report. All measurements are taken on a QEMU-emulated RISC-V environment
(Ubuntu 24.04, rv64imafdch, 4 cores, 4 GB), so absolute throughput figures
are conservative relative to physical RISC-V hardware.

Benchmark sections:
    Part 1 -- Lucas-Kanade optical flow with per-frame timing statistics.
              Shi-Tomasi corner detection on a synthetic 640x480 scene,
              followed by 119 frame-to-frame LK tracking passes.
    Part 2 -- OpenCV DNN inference with an ONNX CNN model built
              programmatically. Measures steady-state throughput after
              backend warmup.
    Part 3 -- NumPy float32 matrix multiplication from 100x100 to 800x800.
              Reports GFLOPS derived from 2*M*N*K / time.

Requirements:
    Python 3.12+, OpenCV 4.6+, NumPy 1.26+, onnx 1.14+
"""

import numpy as np
import cv2
import time
import platform
import os


def benchmark_optical_flow():
    """
    Part 1: Detailed Lucas-Kanade optical flow benchmark.

    Generates 120-frame synthetic scene with four moving targets, detects
    Shi-Tomasi corners on frame 0, and tracks them through frames 1..119.
    Reports per-frame timing statistics including mean, median, std, and
    percentile values.
    """
    print("-" * 60)
    print("PART 1: Lucas-Kanade Optical Flow -- Detailed Breakdown")
    print("-" * 60)

    W, H, N = 640, 480, 120
    np.random.seed(42)

    frames = []
    for i in range(N):
        img = np.ones((H, W, 3), dtype=np.uint8) * 30
        for cx, cy, vx, vy, col in [
            (100, 120, 2, 1, (255, 0, 0)),
            (300, 200, -1, 2, (0, 255, 0)),
            (500, 300, 1, -1, (0, 0, 255)),
            (200, 400, 3, 0, (255, 255, 0)),
        ]:
            x = cx + vx * i
            y = cy + vy * i
            cv2.circle(img, (int(x), int(y)), 15, col, -1)
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    prev_gray = frames[0]
    t0 = time.time()
    corners = cv2.goodFeaturesToTrack(prev_gray, maxCorners=50, qualityLevel=0.01, minDistance=20)
    shi_time = (time.time() - t0) * 1000
    print(f"  Shi-Tomasi detection: {shi_time:.2f} ms, {len(corners)} corners")

    lk_params = dict(
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    frame_times = []
    active_counts = []
    for i in range(1, N):
        t0 = time.time()
        new_corners, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, frames[i], corners, None, **lk_params
        )
        ft = (time.time() - t0) * 1000
        frame_times.append(ft)
        good_new = new_corners[status.flatten() == 1]
        active_counts.append(len(good_new))
        corners = good_new.reshape(-1, 1, 2)
        prev_gray = frames[i]

    ft = np.array(frame_times)
    print(f"  LK tracking statistics over {N - 1} frames:")
    print(f"    Mean:   {np.mean(ft):.2f} ms")
    print(f"    Median: {np.median(ft):.2f} ms")
    print(f"    Std:    {np.std(ft):.3f} ms")
    print(f"    Min:    {np.min(ft):.2f} ms")
    print(f"    Max:    {np.max(ft):.2f} ms")
    print(f"    P25:    {np.percentile(ft, 25):.2f} ms")
    print(f"    P75:    {np.percentile(ft, 75):.2f} ms")
    print(f"    P95:    {np.percentile(ft, 95):.2f} ms")
    print(f"    FPS:    {1000 / np.mean(ft):.1f}")
    print(f"  Active points: start={active_counts[0]}, end={active_counts[-1]}")
    print()


def build_onnx_cnn():
    """
    Build a 2-conv CNN as an ONNX model and return its file path and size.
    The model uses random weights; this benchmark measures inference speed,
    not classification accuracy.
    """
    import onnx
    from onnx import helper, TensorProto

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 28, 28])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])

    W1 = helper.make_tensor("w1", TensorProto.FLOAT, [8, 1, 3, 3],
        np.random.randn(8, 1, 3, 3).astype(np.float32).flatten().tolist())
    B1 = helper.make_tensor("b1", TensorProto.FLOAT, [8],
        np.zeros(8, dtype=np.float32).tolist())
    W2 = helper.make_tensor("w2", TensorProto.FLOAT, [16, 8, 3, 3],
        np.random.randn(16, 8, 3, 3).astype(np.float32).flatten().tolist())
    B2 = helper.make_tensor("b2", TensorProto.FLOAT, [16],
        np.zeros(16, dtype=np.float32).tolist())
    W3 = helper.make_tensor("w3", TensorProto.FLOAT, [10, 784],
        np.random.randn(10, 784).astype(np.float32).flatten().tolist())
    B3 = helper.make_tensor("b3", TensorProto.FLOAT, [10],
        np.zeros(10, dtype=np.float32).tolist())

    nodes = [
        helper.make_node("Conv",    ["input", "w1", "b1"], ["c1"], kernel_shape=[3,3], pads=[1,1,1,1]),
        helper.make_node("Relu",    ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2,2], strides=[2,2]),
        helper.make_node("Conv",    ["p1", "w2", "b2"], ["c2"], kernel_shape=[3,3], pads=[1,1,1,1]),
        helper.make_node("Relu",    ["c2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[2,2], strides=[2,2]),
        helper.make_node("Flatten", ["p2"], ["flat"], axis=1),
        helper.make_node("Gemm",    ["flat", "w3", "b3"], ["gemm"]),
        helper.make_node("Softmax", ["gemm"], ["output"], axis=1),
    ]
    graph = helper.make_graph(nodes, "cnn", [X], [Y], [W1,B1,W2,B2,W3,B3])
    model = helper.make_model(graph, producer_name="riscv-benchmark")
    model.opset_import[0].version = 11
    path = "/tmp/bench_model.onnx"
    onnx.save(model, path)
    return path, os.path.getsize(path)


def benchmark_dnn():
    """
    Part 2: OpenCV DNN inference benchmark.

    Builds an ONNX CNN model, loads it with OpenCV DNN, and measures
    per-inference latency over 20 tests after 3 warmup passes.
    """
    print("-" * 60)
    print("PART 2: OpenCV DNN -- Detailed Inference Benchmark")
    print("-" * 60)

    mpath, fsize = build_onnx_cnn()
    print(f"  Model file size: {fsize} bytes")

    net = cv2.dnn.readNetFromONNX(mpath)
    print(f"  Layers: {len(net.getLayerNames())}")

    blob = np.random.randn(1, 1, 28, 28).astype(np.float32)
    net.setInput(blob)
    net.forward()

    n_warmup, n_test = 3, 20
    for _ in range(n_warmup):
        blob = np.random.randn(1, 1, 28, 28).astype(np.float32)
        net.setInput(blob)
        net.forward()

    all_times = []
    for i in range(n_test):
        blob = np.random.randn(1, 1, 28, 28).astype(np.float32)
        t0 = time.time()
        net.setInput(blob)
        out = net.forward()
        dt = (time.time() - t0) * 1000
        all_times.append(dt)
        pred = np.argmax(out)
        conf = out[0][pred]
        print(f"  Test {i+1:2d}: {dt:.2f} ms  |  class={pred}  conf={conf:.4f}")

    at = np.array(all_times)
    print()
    print(f"  DNN inference statistics ({n_test} tests, {n_warmup} warmup):")
    print(f"    Mean:       {np.mean(at):.2f} ms")
    print(f"    Median:     {np.median(at):.2f} ms")
    print(f"    Std:        {np.std(at):.3f} ms")
    print(f"    Min:        {np.min(at):.2f} ms")
    print(f"    Max:        {np.max(at):.2f} ms")
    print(f"    P95:        {np.percentile(at, 95):.2f} ms")
    print(f"    Throughput: {1000 / np.mean(at):.1f} img/s")
    print()


def benchmark_matmul():
    """
    Part 3: NumPy float32 matrix multiplication benchmark.

    Tests five square matrix sizes from 100 to 800, reporting GFLOPS
    derived from 2*M*N*K / time. Each size runs 5 times after a warmup.
    """
    print("-" * 60)
    print("PART 3: NumPy Matrix Multiplication Benchmark")
    print("-" * 60)

    sizes = [(100, 100), (200, 200), (300, 300), (500, 500), (800, 800)]
    for M, N in sizes:
        A = np.random.randn(M, N).astype(np.float32)
        B = np.random.randn(N, M).astype(np.float32)
        _ = A @ B

        runs = []
        for _ in range(5):
            t0 = time.time()
            C = A @ B
            runs.append((time.time() - t0) * 1000)
        runs = np.array(runs)
        gflops = 2.0 * M * N * M / (np.mean(runs) / 1000) / 1e9
        print(f"  {M}x{N} @ {N}x{M}: mean={np.mean(runs):.2f} ms  median={np.median(runs):.2f} ms  {gflops:.3f} GFLOPS")
    print()


def main():
    print("=" * 60)
    print("  RISC-V CV BENCHMARK SUITE")
    print("=" * 60)
    print(f"  Platform: {platform.machine()}")
    print(f"  OpenCV:   {cv2.__version__}")
    print(f"  NumPy:    {np.__version__}")
    print()

    benchmark_optical_flow()
    benchmark_dnn()
    benchmark_matmul()

    print("=" * 60)
    print("  BENCHMARK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
