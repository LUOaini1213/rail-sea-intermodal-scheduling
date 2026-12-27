"""Compute the results a second time in another folder and compare.

python scripts/rerun_check.py FOLDER [small,medium,large_s1]

The second argument limits the second run to some sizes or instances; leave it out to repeat all.
Writes results/rerun_check.json. Run times are not compared. The folder is kept, so an interrupted
run can be continued.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import _path  # noqa: F401  (must come before railsea)

import run_experiments

ROOT = Path(__file__).resolve().parents[1]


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


def content(folder: Path, name: str, instances: set):
    """The part of a result file that belongs to the instances that were run twice."""
    d = json.loads((folder / name).read_text(encoding="utf-8"))
    if "rows" not in d:
        return d
    return {k: [r for r in d[k] if r["instance"] in instances] for k in ("rows", "controls") if k in d}


def main(folder: str, only: str = "") -> int:
    out = Path(folder)
    limit = ["--only", only] if only else []
    run_experiments.main(["--out", str(out), *limit])
    instances = {r["instance"] for r in json.loads((out / "static.json").read_text(encoding="utf-8"))["rows"]}
    files, total, diffs = {}, 0, []
    for f in ("static.json", "tradeoff.json", "replan.json", "page.json"):
        a, b = content(ROOT / "results", f, instances), content(out, f, instances)
        d = differences(a, b)
        files[f] = {"values": leaves(a), "different": len(d)}
        total += leaves(a)
        diffs += [f"{f}{x}" for x in d]
    text = (f"{len(instances)} 个算例从头重算一遍，对照 {total} 个值，"
            + ("全部相同。" if not diffs else f"有 {len(diffs)} 个不同（见 `results/rerun_check.json`）。"))
    (ROOT / "results" / "rerun_check.json").write_text(json.dumps(
        {"instances": sorted(instances), "instance_count": len(instances), "values": total, "different": len(diffs),
         "files": files, "examples": diffs[:20], "text_cn": text}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
