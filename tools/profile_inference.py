#!/usr/bin/env python3
"""Profile end-to-end per-scene inference with the configured TTA policy."""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from pointcept.datasets import collate_fn
from pointcept.engines.defaults import default_setup
from pointcept.engines.test import TESTERS
from pointcept.utils.config import Config


MIB = 1024**2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--warmup-scenes", type=int, default=3)
    parser.add_argument(
        "--max-scenes", type=int, default=None, help="Limit measured scenes"
    )
    parser.add_argument("--output", help="Optional one-row CSV output path")
    return parser.parse_args()


def run_scene(model, scene, empty_cache=False):
    fragments = scene[0]["fragment_list"]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for fragment in fragments:
            input_dict = collate_fn([fragment])
            for key, value in input_dict.items():
                if isinstance(value, torch.Tensor):
                    input_dict[key] = value.cuda(non_blocking=True)
            model(input_dict)
            if empty_cache:
                torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    allocated = torch.cuda.memory_allocated() / MIB
    peak = torch.cuda.max_memory_allocated() / MIB
    return elapsed, allocated, peak


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for sparse inference profiling")
    if args.warmup_scenes < 0:
        raise ValueError("--warmup-scenes cannot be negative")
    if args.max_scenes is not None and args.max_scenes < 1:
        raise ValueError("--max-scenes must be positive")

    cfg = Config.fromfile(args.config_file)
    cfg.weight = args.weight
    cfg.resume = False
    cfg.batch_size_test = 1
    cfg.num_worker = 1
    cfg.save_path = "exp/profile"
    cfg = default_setup(cfg)

    tester = TESTERS.build(dict(cfg=cfg, **cfg.test))
    tester.model.eval()
    durations = []
    allocated_memory = []
    peak_memory = []
    warmup_done = 0

    for scene in tester.test_loader:
        elapsed, allocated, peak = run_scene(
            tester.model, scene, empty_cache=cfg.empty_cache
        )
        if warmup_done < args.warmup_scenes:
            warmup_done += 1
            continue
        durations.append(elapsed)
        allocated_memory.append(allocated)
        peak_memory.append(peak)
        if args.max_scenes is not None and len(durations) >= args.max_scenes:
            break

    if not durations:
        raise RuntimeError("No measured scenes remain after warm-up")

    mean_time = statistics.fmean(durations)
    result = {
        "config": args.config_file,
        "checkpoint": args.weight,
        "num_scenes": len(durations),
        "warmup_scenes": warmup_done,
        "tta_count": len(cfg.data.test.test_cfg.aug_transform),
        "mean_time_s": mean_time,
        "std_time_s": statistics.pstdev(durations),
        "throughput_scenes_per_s": 1.0 / mean_time,
        "avg_allocated_memory_mb": statistics.fmean(allocated_memory),
        "peak_allocated_memory_mb": max(peak_memory),
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
    }

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=result.keys())
            writer.writeheader()
            writer.writerow(result)


if __name__ == "__main__":
    main()
