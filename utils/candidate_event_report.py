#!/usr/bin/env python3
"""Write a read-only candidate event catalogue for an inference tag."""

from __future__ import annotations

import argparse
import csv
import logging
import sqlite3
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-tag", required=True, help="Plain inference run tag")
    parser.add_argument("--display-tag", help="Run display tag for artifact names and lookups")
    parser.add_argument("--db-path", type=Path, help="Path to the run database")
    parser.add_argument("--out-dir", type=Path, help="Directory for the event and stamp reports")
    parser.add_argument("--stamp-dir", type=Path, help="Directory holding copied stamp sidecars")
    parser.add_argument("--reference-cloud", type=Path, help="Survey reference cloud NPZ")
    parser.add_argument(
        "--figures", type=int, default=0, metavar="N", help="Render the first N events"
    )
    parser.add_argument(
        "--event-id",
        dest="event_ids",
        action="append",
        metavar="ID",
        help="Render the event with this identifier (repeatable)",
    )
    parser.add_argument(
        "--recurrence-window-mhz", type=float, help="Recurrence window (default 0.2)"
    )
    parser.add_argument(
        "--min-targets", type=int, help="Targets required for recurrence (default 3)"
    )
    parser.add_argument(
        "--exclude-frequency-range",
        dest="exclusion_ranges",
        type=float,
        nargs=2,
        action="append",
        metavar=("LO", "HI"),
        help="Override the report's exclusion ranges in MHz (repeatable)",
    )
    args = parser.parse_args(argv)
    options = {key: value for key, value in vars(args).items() if value is not None}

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from aetherscan.candidate_events import (  # noqa: PLC0415
        ReportPublishError,
        write_candidate_event_report,
    )

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        paths = write_candidate_event_report(**options)
    except ReportPublishError as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if paths is None:
        print(f"No live candidates for tag {args.save_tag!r}.")
    else:
        for path in paths:
            print(path)
        if args.figures > 0 or args.event_ids:
            with paths[0].open(newline="", encoding="utf-8") as file:
                figures_written = sum(bool(row["figure"]) for row in csv.DictReader(file))
            print(f"Wrote {figures_written} event figure(s) to {paths[0].parent / 'events'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
