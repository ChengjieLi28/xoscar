#!/usr/bin/env python3
# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Compare two ``benchmark_collective.py`` result JSON files.

Usage::

    python python/benchmarks/compare_collective.py \\
        --baseline python/benchmarks/results/baseline-windows-libuv.json \\
        --candidate python/benchmarks/results/candidate-windows-libuv.json \\
        --markdown delta.md --json delta.json

Produces a markdown delta table and a JSON comparison file using the same
helper as ``benchmark_collective.py --compare-to BASELINE.json``.  Rows whose
baseline/candidate ``valid`` flag is false (e.g. pre-fix T01 scatter through
ProcessGroupGloo) are excluded from delta percentages and listed separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_collective import (  # noqa: E402
    compare_reports,
    format_comparison_markdown,
    load_report,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    baseline = load_report(args.baseline)
    candidate = load_report(args.candidate)
    cmp = compare_reports(baseline, candidate)
    markdown = format_comparison_markdown(cmp)
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(markdown, encoding="utf-8")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(cmp, indent=2), encoding="utf-8")
    if not args.quiet:
        print(markdown)
        print(f"status counts: {cmp['status_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
