#!/usr/bin/env python3
"""
Demo: Pixi-orchestrated multi-stage ML pipeline for handwritten digit recognition.

This demo showcases what Pixi's task system provides that a default Python
environment cannot easily replicate: structured, reproducible, multi-stage
workflow orchestration without shell scripts or Makefiles.

In a default Python setup, running a multi-stage ML pipeline requires either:
  - Manually executing each script in the correct order, remembering flags
  - Writing a shell script or Makefile to chain the stages
  - Documenting the pipeline steps in a README that inevitably goes stale

With Pixi, the pipeline is defined declaratively in pixi.toml as tasks with
explicit dependencies. Any team member, on any platform, runs:

    pixi run full-pipeline

and Pixi handles the rest: preprocess -> train -> evaluate, in order, with
clean error propagation and consistent execution.

Pipeline stages:
    Stage 1 (preprocess): Load digits dataset, normalize features, train/test split
    Stage 2 (train):        Train SVM classifier with grid search, save model
    Stage 3 (evaluate):     Load model, evaluate on test set, export report and plots

This script is deliberately written as a single file with subcommands rather
than three separate scripts, so the entire pipeline logic lives in one place
and the pixi.toml tasks become thin wrappers around self-documenting commands.

Requirements:
    Python 3.12+, NumPy 1.26+, scikit-learn 1.4+, matplotlib 3.6+
"""

import numpy as np
import argparse
import pickle
import json
import time
import os
import sys


DATA_DIR = "/tmp/pixi-pipeline-data"
MODEL_PATH = os.path.join(DATA_DIR, "svm_model.pkl")
SPLITS_PATH = os.path.join(DATA_DIR, "splits.npz")
REPORT_PATH = os.path.join(DATA_DIR, "evaluation_report.json")
CONFUSION_PLOT = "/tmp/pixi_pipeline_confusion.pdf"


def stage_preprocess():
    """
    Stage 1: Load the digits dataset, normalize to [0,1], split 80/20,
    and persist the splits to disk for later stages to consume.

    This stage would typically be run as: pixi run preprocess
    """
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    os.makedirs(DATA_DIR, exist_ok=True)

    print("Loading digits dataset (1797 samples, 8x8 images, 10 classes)...")
    digits = load_digits()
    X = digits.data.astype(np.float32) / 16.0
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    np.savez(SPLITS_PATH, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set:     {len(X_test)} samples")
    print(f"  Features:     {X.shape[1]} (flattened 8x8 pixels)")
    print(f"  Classes:      {len(np.unique(y))}")
    print(f"  Splits saved to: {SPLITS_PATH}")
    print("Stage 1 (preprocess): DONE\n")


def stage_train():
    """
    Stage 2: Train an SVM classifier with grid search over hyperparameters,
    persist the best model to disk.

    This stage would typically be run as: pixi run train
    """
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV

    if not os.path.exists(SPLITS_PATH):
        print("ERROR: Splits not found. Run 'pixi run preprocess' first.", file=sys.stderr)
        sys.exit(1)

    data = np.load(SPLITS_PATH)
    X_train, y_train = data["X_train"], data["y_train"]

    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": [0.001, 0.01, 0.1, 1],
        "kernel": ["rbf"],
    }

    print("Training SVM classifier with 5-fold grid search...")
    print(f"  Parameter grid: {len(param_grid['C']) * len(param_grid['gamma'])} combinations x 5 folds = 80 fits")

    t0 = time.time()
    grid = GridSearchCV(
        SVC(random_state=42), param_grid, cv=5,
        scoring="accuracy", n_jobs=1
    )
    grid.fit(X_train, y_train)
    elapsed = time.time() - t0

    best = grid.best_estimator_
    print(f"  Training completed in {elapsed:.1f} s")
    print(f"  Best params: C={best.C}, gamma={best.gamma}")
    print(f"  Best CV accuracy: {grid.best_score_:.4f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best, f)
    print(f"  Model saved to: {MODEL_PATH}")
    print("Stage 2 (train): DONE\n")


def stage_evaluate():
    """
    Stage 3: Load the trained model, evaluate on the held-out test set,
    generate a classification report and a confusion matrix plot.

    This stage would typically be run as: pixi run evaluate
    """
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(MODEL_PATH) or not os.path.exists(SPLITS_PATH):
        print("ERROR: Model or splits not found. Run 'pixi run full-pipeline' first.",
              file=sys.stderr)
        sys.exit(1)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    data = np.load(SPLITS_PATH)
    X_test, y_test = data["X_test"], data["y_test"]

    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = (time.time() - t0) * 1000 / len(X_test)

    accuracy = np.mean(y_pred == y_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    results = {
        "accuracy": float(accuracy),
        "n_test_samples": len(y_test),
        "avg_inference_ms": round(infer_time, 4),
        "per_class_precision": {str(k): round(v["precision"], 4) for k, v in report.items() if k.isdigit()},
        "per_class_recall": {str(k): round(v["recall"], 4) for k, v in report.items() if k.isdigit()},
        "per_class_f1": {str(k): round(v["f1-score"], 4) for k, v in report.items() if k.isdigit()},
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Test accuracy: {accuracy:.4f} ({results['n_test_samples']} samples)")
    print(f"  Avg inference time: {results['avg_inference_ms']:.3f} ms/sample")
    print(f"  Report saved to: {REPORT_PATH}")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (acc={accuracy:.3f})")
    plt.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(CONFUSION_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix plot: {CONFUSION_PLOT}")
    print("Stage 3 (evaluate): DONE\n")


def main():
    parser = argparse.ArgumentParser(
        description="Pixi-orchestrated ML pipeline for digit recognition"
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    sub.add_parser("preprocess", help="Load data, normalize, split train/test")
    sub.add_parser("train", help="Train SVM with grid search, save model")
    sub.add_parser("evaluate", help="Evaluate model, export report and plots")
    sub.add_parser("full-pipeline", help="Run all three stages in order")

    args = parser.parse_args()

    stages = {
        "preprocess": stage_preprocess,
        "train": stage_train,
        "evaluate": stage_evaluate,
        "full-pipeline": lambda: (
            stage_preprocess(), stage_train(), stage_evaluate(), print("=== Full pipeline complete ===")
        ),
    }

    print(f"\n{'=' * 55}")
    print(f"  Pixi ML Pipeline — Stage: {args.stage}")
    print(f"{'=' * 55}\n")
    stages[args.stage]()


if __name__ == "__main__":
    main()
