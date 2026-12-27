"""Recompute the small instances from scratch and compare with results/: python scripts/quick_check.py

Takes a few minutes. Works in a temporary folder and changes nothing in the repository.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import run_experiments
from rerun_check import ROOT, differences, leaves

SIZE = "small"


def part(folder: Path, name: str) -> dict:
    """What a result file says about the small instances."""
    d = json.loads((folder / name).read_text(encoding="utf-8"))
    keep = {k: [r for r in v if r["size"] == SIZE] for k, v in d.items() if isinstance(v, list)}
    for r in keep.get("rows", []):
        r.pop("copt", None)                 # optional solver, may not be installed
    return keep


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="railsea_quick_"))
    try:
        run_experiments.main(["--out", str(tmp), "--only", SIZE, "static", "tradeoff", "replan"])
        bad, total = [], 0
        for f in ("static.json", "tradeoff.json", "replan.json"):
            a, b = part(ROOT / "results", f), part(tmp, f)
            total += leaves(a)
            bad += [f"{f}{x}" for x in differences(a, b)]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"小档重算完，对照 {total} 个值，" + ("全部相同。" if not bad else f"{len(bad)} 个不同："))
    print("\n".join(bad[:20]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
