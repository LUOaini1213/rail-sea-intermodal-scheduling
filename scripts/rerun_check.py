"""Compute everything a second time in another folder and compare: python scripts/rerun_check.py FOLDER

Writes results/rerun_check.json. Run times are not compared. The folder is kept, so an interrupted
run can be continued.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import run_experiments

ROOT = Path(__file__).resolve().parents[1]
FILES = ("static.json", "tradeoff.json", "replan.json", "page.json")


def differences(a, b, where="") -> list:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in differences(a.get(k), b.get(k), f"{where}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{where}/{i}")]
    return [] if a == b else [f"{where}: {a} / {b}"]


def leaves(a) -> int:
    if isinstance(a, dict):
        return sum(leaves(v) for v in a.values())
    return sum(leaves(v) for v in a) if isinstance(a, list) else 1


def main(folder: str) -> int:
    out = Path(folder)
    run_experiments.main(["--out", str(out)])
    files, total, diffs = {}, 0, []
    for f in FILES:
        a, b = (json.loads((d / f).read_text(encoding="utf-8")) for d in (ROOT / "results", out))
        d = differences(a, b)
        n = leaves(a)
        files[f] = {"values": n, "different": len(d)}
        total += n
        diffs += [f"{f}{x}" for x in d]
    text = (f"四个结果文件共 {total} 个值，全部相同。" if not diffs else
            f"四个结果文件共 {total} 个值，有 {len(diffs)} 个不同（见 `results/rerun_check.json`）。")
    (ROOT / "results" / "rerun_check.json").write_text(json.dumps(
        {"values": total, "different": len(diffs), "files": files, "examples": diffs[:20], "text_cn": text},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
