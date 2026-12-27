#!/usr/bin/env python3
"""Sample native-resolution training backgrounds from an inference catalog."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, help="Inference-format catalog CSV")
    parser.add_argument("--out-dir", required=True, help="Output and resume directory")
    parser.add_argument("--cadences-per-band", required=True, type=int)
    parser.add_argument("--channels-per-cadence", required=True, type=int)
    parser.add_argument("--random-per-channel", required=True, type=int)
    parser.add_argument("--hits-per-channel", required=True, type=int)
    parser.add_argument(
        "--hit-threshold", default=512, type=float, help="ON k² threshold (default 512)"
    )
    parser.add_argument("--exclude-targets", nargs="+", action="extend", default=[])
    parser.add_argument("--exclude-targets-file", help="File with one excluded target per line")
    parser.add_argument("--exclude-groups", nargs="+", action="extend", default=[])
    parser.add_argument("--partition-by", default="Session", help="Partition group catalog column")
    parser.add_argument("--stratify-by", default="Band", help="Partition stratum catalog column")
    parser.add_argument(
        "--pfb-cache-dir", help="PFB response cache directory (default: data path/cache/pfb)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--manifest-interval-s", type=float, default=30)
    parser.add_argument("--read-timeout-s", type=float, default=60)
    parser.add_argument("--read-retries", type=int, default=2)
    parser.add_argument("--max-consecutive-read-failures", type=int, default=10)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from aetherscan.backgrounds import compile_backgrounds  # noqa: PLC0415

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        manifest = compile_backgrounds(**vars(args))
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Cadence shards: {len(manifest['shards'])}. Cadences skipped: {len(manifest['skipped'])}."
    )


if __name__ == "__main__":
    main()
