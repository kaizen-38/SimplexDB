#!/usr/bin/env python3
"""Summarize criterion results for the distance benchmarks as Markdown.

Reads target/criterion/**/new/{benchmark,estimates}.json and prints one table
per benchmark group: median time per backend, and speedup relative to the
naive scalar kernel.

Usage: python3 scripts/bench_table.py [criterion_dir]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

BACKEND_ORDER = ["scalar", "chunked", "neon", "avx2"]


def load(criterion_dir: Path):
    # results[group][dim][backend] = median ns
    results = defaultdict(lambda: defaultdict(dict))
    for bench_file in criterion_dir.glob("**/new/benchmark.json"):
        meta = json.loads(bench_file.read_text())
        estimates = json.loads((bench_file.parent / "estimates.json").read_text())
        group = meta["group_id"]
        backend = meta["function_id"]
        dim = int(meta["value_str"])
        results[group][dim][backend] = estimates["median"]["point_estimate"]
    return results


def fmt_time(ns: float) -> str:
    if ns >= 1e6:
        return f"{ns / 1e6:.2f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.2f} µs"
    return f"{ns:.1f} ns"


def table(group: str, by_dim) -> str:
    present = {b for row in by_dim.values() for b in row}
    backends = [b for b in BACKEND_ORDER if b in present]
    header = ["dim"] + [f"{b}" for b in backends] + [f"{b} speedup" for b in backends[1:]]
    lines = [f"### `{group}`", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for dim in sorted(by_dim):
        row = by_dim[dim]
        base = row.get("scalar")
        cells = [str(dim)] + [fmt_time(row[b]) if b in row else "-" for b in backends]
        for b in backends[1:]:
            cells.append(f"{base / row[b]:.1f}x" if base and b in row else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    criterion_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
    results = load(criterion_dir)
    if not results:
        print(f"no criterion results under {criterion_dir}", file=sys.stderr)
        return 1
    print("\n\n".join(table(g, results[g]) for g in sorted(results)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
