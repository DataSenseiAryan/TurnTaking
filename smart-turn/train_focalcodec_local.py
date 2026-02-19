#!/usr/bin/env python3
"""
Local training script for FocalCodec turn-taking models.
Runs training, benchmarking, and export on the local machine.
This is the local equivalent of the Modal-based training script.

Mirrors the interface of the original train_local.py.

Usage:
    # Train Mamba2 variant
    python train_focalcodec_local.py --training-run-name focal-mamba-v1 --model mamba

    # Train Attention variant
    python train_focalcodec_local.py --training-run-name focal-attn-v1 --model attention

    # Benchmark a trained checkpoint (accuracy + latency, generates markdown report)
    python train_focalcodec_local.py --benchmark ./output/focal-mamba-v1/best.pt

    # Latency-only benchmark of both variants head-to-head (no training needed)
    python train_focalcodec_local.py --latency-benchmark

    # Export attention model to ONNX
    python train_focalcodec_local.py --export ./output/focal-attn-v1/best.pt
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import argparse
import glob

import train_focalcodec_mamba as train


def training_run(run_name: str, backbone_type: str, output_dir: str = "./output"):
    return train.do_training_run(run_name=run_name, backbone_type=backbone_type, output_dir=output_dir)


def benchmark_run(checkpoint_paths):
    return train.do_benchmark_run(checkpoint_paths=checkpoint_paths)


def latency_benchmark_run(device: str = "cuda", num_runs: int = 500, batch_size: int = 1):
    return train.run_benchmark(device_str=device, num_runs=num_runs, batch_size=batch_size)


def export_run(checkpoint_path: str, output_path: str = None):
    device = train.get_device()
    model = train.load_checkpoint(checkpoint_path, device)
    model.eval()
    if output_path is None:
        output_path = checkpoint_path.replace(".pt", "_head.onnx")
    return train.export_to_onnx(model, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Local training, benchmarking, and export for FocalCodec turn-taking models"
    )
    parser.add_argument(
        "--training-run-name",
        type=str,
        default=None,
        help="Name for the training run",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["mamba", "attention"],
        default="mamba",
        help="Model variant to train (default: mamba)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Output directory for training artifacts (default: ./output)",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Path to checkpoint (.pt) or directory containing checkpoints to benchmark",
    )
    parser.add_argument(
        "--latency-benchmark",
        action="store_true",
        help="Run latency-only benchmark of both variants head-to-head (no checkpoint needed)",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Path to checkpoint (.pt) to export to ONNX (attention variant only)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override training batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate",
    )

    args = parser.parse_args()

    if args.training_run_name is not None:
        if args.epochs is not None:
            train.CONFIG["num_epochs"] = args.epochs
        if args.batch_size is not None:
            train.CONFIG["train_batch_size"] = args.batch_size
        if args.lr is not None:
            train.CONFIG["learning_rate"] = args.lr

        print(f"Starting training run: {args.training_run_name}")
        print(f"Model variant: {args.model}")
        print(f"Output directory: {args.output_dir}")
        training_run(
            run_name=args.training_run_name,
            backbone_type=args.model,
            output_dir=args.output_dir,
        )

    if args.benchmark is not None:
        path = args.benchmark
        if os.path.isdir(path):
            checkpoint_paths = glob.glob(os.path.join(path, "*.pt"))
        else:
            checkpoint_paths = [path]
        print(f"Starting benchmark for: {checkpoint_paths}")
        benchmark_run(checkpoint_paths=checkpoint_paths)

    if args.latency_benchmark:
        print("Starting latency benchmark (both variants, random weights)...")
        latency_benchmark_run()

    if args.export is not None:
        print(f"Exporting checkpoint to ONNX: {args.export}")
        export_run(checkpoint_path=args.export)

    if all(x is None or x is False for x in [
        args.training_run_name, args.benchmark, args.latency_benchmark, args.export
    ]):
        parser.print_help()


if __name__ == "__main__":
    main()
