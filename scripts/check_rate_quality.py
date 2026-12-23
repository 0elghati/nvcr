#!/usr/bin/env python3
"""Fail when NVCR spends more bits than the pinned reference at equal quality.

Reads the rd-points.csv of a matched measurement campaign (NVCR and Python on the
same inputs) and prints the BD-rate of every sequence and GOP on complete-file
bytes, which include all framing, and on entropy bytes alone.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from measurement_metrics import bd_rate


def curves(path: Path) -> dict:
    points = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            points[row["sequence"], int(row["gop"])][row["implementation"]].append(row)
    for key, sides in points.items():
        if set(sides) != {"nvcr", "python"}:
            raise ValueError(f"{key}: expected nvcr and python curves, found {sorted(sides)}")
    if not points:
        raise ValueError("no rate-quality points")
    return points


def rate_change(sides: dict, rate: str) -> float:
    def curve(rows: list[dict]) -> list[tuple[float, float]]:
        ordered = sorted(rows, key=lambda row: int(row["qp"]))
        return [(float(row[rate]), float(row["psnr_yuv_db"])) for row in ordered]

    return bd_rate(curve(sides["python"]), curve(sides["nvcr"]))["bd_rate_percent"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rd_points", type=Path)
    parser.add_argument("--limit", type=float, required=True,
                        help="largest accepted BD-rate on complete-file bytes, in percent")
    args = parser.parse_args()
    failed = False
    for (sequence, gop), sides in sorted(curves(args.rd_points).items()):
        total, entropy = (rate_change(sides, rate) for rate in ("file_bpp", "entropy_bpp"))
        over = total > args.limit
        failed |= over
        print(f"{sequence:20s} GOP {gop:3d}  file {total:+8.2f} %  entropy {entropy:+7.2f} %"
              f"{'  over the limit' if over else ''}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
