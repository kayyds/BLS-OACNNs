#!/usr/bin/env python3
"""Extract the last per-class IoU/accuracy block from a Pointcept log."""

import argparse
import csv
import re
from pathlib import Path


CLASS_PATTERN = re.compile(
    r"Class_(?P<index>\d+)\s*-\s*(?P<name>.*?)\s+Result:\s*"
    r"iou/accuracy\s+(?P<iou>[0-9.]+)/(?P<accuracy>[0-9.]+)"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    log_path = Path(args.log)
    rows = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = CLASS_PATTERN.search(line)
        if match:
            row = match.groupdict()
            index = int(row["index"])
            rows[index] = {
                "class_index": index,
                "class_name": row["name"].strip(),
                "iou": float(row["iou"]),
                "accuracy": float(row["accuracy"]),
            }
    if not rows:
        raise RuntimeError(f"No semantic class metrics found in {log_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("class_index", "class_name", "iou", "accuracy"),
        )
        writer.writeheader()
        writer.writerows(rows[index] for index in sorted(rows))
    print(f"Exported {len(rows)} classes to {output_path}")


if __name__ == "__main__":
    main()
