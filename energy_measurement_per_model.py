#!/usr/bin/env python3
"""
measure_models_nvml.py

Run several PyTorch models on GPU, sample power via NVML, integrate energy, save CSV.

Usage:
    python measure_models_nvml.py \
        --batch-size 32 \
        --iters 200 \
        --sample-interval 0.1 \
        --out-prefix run_results

Notes:
- Requires NVIDIA drivers + pynvml.
- Adjust batch size to avoid OOM.
"""

import time
import threading
import argparse
import csv
import os
from typing import List, Dict

import torch
import torchvision.models as models
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

try:
    import pynvml
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False


class NVMLSampler:
    """Threaded sampler for NVML GPU power data (millwatts)."""
    def __init__(self, gpu_index=0, interval_s=0.1):
        if not NVML_AVAILABLE:
            raise RuntimeError("pynvml not available. Install with `pip install pynvml`.")
        self.gpu_index = gpu_index
        self.interval = float(interval_s)
        self._samples = []  # list of (timestamp, power_mW)
        self._stop_event = threading.Event()
        self._thread = None

        # init NVML and get handle
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        if gpu_index >= device_count:
            raise IndexError(f"Requested GPU index {gpu_index} but NVML reports {device_count} GPUs.")
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

    def start(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run_loop(self):
        while not self._stop_event.is_set():
            ts = time.time()
            try:
                # nvmlDeviceGetPowerUsage returns milliwatts on supported GPUs
                power_mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            except Exception as e:
                # If not supported, record -1 and continue
                power_mw = -1
            self._samples.append((ts, power_mw))
            time.sleep(self.interval)

    def samples(self) -> List[tuple]:
        return list(self._samples)

    def shutdown(self):
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def integrate_energy(samples: List[tuple]) -> List[float]:

    if not samples:
        return []
    times = np.array([s[0] for s in samples], dtype=float)
    p_mw = np.array([s[1] for s in samples], dtype=float)

    # convert milliwatts to watts
    p_w = p_mw / 1000.0

    cumulative = [0.0]
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        # trap area (p[i-1] + p[i]) / 2 * dt
        area = 0.5 * (p_w[i - 1] + p_w[i]) * dt
        cumulative.append(cumulative[-1] + area)
    return cumulative


def run_model_and_measure(model_name: str, model, device: torch.device, batch_size: int, iters: int,
                          sample_interval: float, gpu_index: int, out_prefix: str):
    # prepare input shape: use 3x224x224 for standard ImageNet models
    input_shape = (batch_size, 3, 224, 224)
    model = model.to(device).eval()
    dummy_input = torch.randn(input_shape, device=device)

    # warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()

    sampler = NVMLSampler(gpu_index=gpu_index, interval_s=sample_interval) if NVML_AVAILABLE else None

    # start sampling, then run inference loop
    if sampler:
        sampler.start()
        # give sampler a tiny head-start so we capture a pre-run sample
        time.sleep(min(sample_interval / 2.0, 0.01))

    start_time = time.time()
    it = range(iters)
    with torch.no_grad():
        for _ in tqdm(it, desc=f"Running {model_name}", unit="iter"):
            _ = model(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
    end_time = time.time()

    # small delay so sampler can capture immediate post-run sample
    if sampler:
        time.sleep(min(sample_interval / 2.0, 0.01))
        sampler.stop()
        samples = sampler.samples()
        sampler.shutdown()
    else:
        samples = []

    durations = end_time - start_time
    avg_inf_time = durations / float(iters) if iters > 0 else float('nan')

    # compute energy curve
    cum_energy = integrate_energy(samples) if samples else []

    # prepare CSV output
    os.makedirs(os.path.dirname(out_prefix) if os.path.dirname(out_prefix) else ".", exist_ok=True)
    per_sample_csv = f"{out_prefix}_{model_name}_samples.csv"
    summary_csv = f"{out_prefix}_summary.csv"

    # write per-sample
    if samples:
        with open(per_sample_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "sample_index", "timestamp_unix", "power_mW", "cumulative_energy_J"])
            for i, ((ts, p_mw), e_j) in enumerate(zip(samples, cum_energy)):
                writer.writerow([model_name, i, "{:.6f}".format(ts), float(p_mw), float(e_j)])
    else:
        # create an empty csv to indicate no samples (NVML missing)
        with open(per_sample_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "sample_index", "timestamp_unix", "power_mW", "cumulative_energy_J"])

    # append summary row
    total_energy_j = cum_energy[-1] if cum_energy else float('nan')
    summary_row = {
            "model": model_name,
        "batch_size": batch_size,
        "iterations": iters,
        "total_time_s": durations,
        "avg_inference_time_s": avg_inf_time,
        "total_energy_J": total_energy_j,
        "samples_csv": per_sample_csv,
    }

    # If summary exists, append, else create with header
    write_header = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(summary_row)

    return summary_row


def get_models(device):
    """Return a list of (name, instantiated_model) tuples."""
    model_list = []

    # ResNet18
    r18 = models.resnet18(pretrained=False)  # pretrained not required for perf test
    model_list.append(("resnet18", r18))

    # MobileNet V2
    try:
        mb2 = models.mobilenet_v2(pretrained=False)
    except Exception:
        # older/newer torchvision may have slightly different naming; try generic
        mb2 = models.mobilenet_v2(pretrained=False)
    model_list.append(("mobilenet_v2", mb2))


    try:
        # torchvision >=0.13 has efficientnet_b0
        efb0 = models.efficientnet_b0(pretrained=False)
        model_list.append(("efficientnet_b0", efb0))
    except Exception:
        # fallback: use ResNet34 if efficientnet isn't available
        rn34 = models.resnet34(pretrained=False)
        model_list.append(("resnet34", rn34))

    return model_list


def parse_args():
    parser = argparse.ArgumentParser(description="Measure model energy via NVML during inference.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for dummy input")
    parser.add_argument("--iters", type=int, default=200, help="Number of inference iterations per model")
    parser.add_argument("--sample-interval", type=float, default=0.1, help="NVML sample interval in seconds")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index to sample with NVML")
    parser.add_argument("--out-prefix", type=str, default="results", help="Prefix for output CSV files")
    parser.add_argument("--no-cuda", action="store_true", help="Force CPU (not recommended for NVML)")
    return parser.parse_args()

def plot_energy_curves(models, out_prefix):
    plt.figure(figsize=(8, 5))
    for summary in models:
        csv_path = summary["samples_csv"]
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        # Normalize time so curves start at 0
        t0 = df["timestamp_unix"].iloc[0]
        time_rel = df["timestamp_unix"] - t0
        plt.plot(time_rel, df["cumulative_energy_J"], label=summary["model"])
    plt.xlabel("Time (s)")
    plt.ylabel("Cumulative Energy (J)")
    plt.title("Energy Use of Models")
    plt.legend()
    plt.grid(True, alpha=0.3)
    out_path = f"{out_prefix}_energy_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Energy comparison plot saved to {out_path}")


def main():
    args = parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.no_cuda) else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print("CUDA device name:", torch.cuda.get_device_name(device))
    else:
        print("Running on CPU -- NVML sampling will likely be unavailable or irrelevant.")

    if not NVML_AVAILABLE:
        print("pynvml is not installed or could not be imported. Install with `pip install pynvml` to enable GPU power sampling.")
    else:
        try:
            pynvml.nvmlInit()
            print("NVML initialized. GPU count:", pynvml.nvmlDeviceGetCount())
            pynvml.nvmlShutdown()
        except Exception as e:
            print("NVML init failed:", e)

    torch.backends.cudnn.benchmark = True

    models_to_run = get_models(device)

    overall_summaries = []
    for model_name, model in models_to_run:
        print("\n=== Running model:", model_name)
        summary = run_model_and_measure(
                model_name=model_name,
            model=model,
            device=device,
            batch_size=args.batch_size,
            iters=args.iters,
            sample_interval=args.sample_interval,
            gpu_index=args.gpu,
            out_prefix=args.out_prefix,
        )
        overall_summaries.append(summary)
        print("Summary:", summary)



    df = pd.DataFrame(overall_summaries)
    main_summary_csv = f"{args.out_prefix}_runs_overview.csv"
    df.to_csv(main_summary_csv, index=False)
    print(f"\nDone. Per-sample CSVs written as {args.out_prefix}_<model>_samples.csv, summaries appended to {args.out_prefix}_summary.csv, overview saved to {main_summary_csv}.")
    plot_energy_curves(overall_summaries, args.out_prefix)

if __name__ == "__main__":
    main()
