#!/usr/bin/env python3
"""Report registered and trainable parameter counts for a config."""

import argparse
import json

from pointcept.models import build_model
from pointcept.utils.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument(
        "--json", action="store_true", help="Print a machine-readable JSON object"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config_file)
    model = build_model(cfg.model)

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    frozen = total - trainable
    buffers = sum(buffer.numel() for buffer in model.buffers())
    result = {
        "config": args.config_file,
        "registered_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "buffers": buffers,
        "registered_parameters_m": total / 1e6,
        "trainable_parameters_m": trainable / 1e6,
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Config: {args.config_file}")
        print(f"Registered parameters: {total:,} ({total / 1e6:.4f} M)")
        print(f"Trainable parameters:  {trainable:,} ({trainable / 1e6:.4f} M)")
        print(f"Frozen parameters:     {frozen:,} ({frozen / 1e6:.4f} M)")
        print(f"Buffers:               {buffers:,}")
        print("Paper tables in this repository use trainable parameters.")


if __name__ == "__main__":
    main()
