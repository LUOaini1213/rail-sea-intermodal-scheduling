"""One command for everything: python scripts/run_all.py [--resume]

Recomputes the results from scratch (--resume keeps finished steps), then draws the figure and writes
the web page and the README. Takes one to two hours on a laptop.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    fresh = [] if "--resume" in sys.argv else ["--fresh"]
    for step in (["calibrate_rehandle.py"], ["run_experiments.py", *fresh], ["figures.py"], ["build_page.py"],
                 ["build_readme.py"]):
        print("==", " ".join(step), flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / step[0]), *step[1:]], check=True, env=env, cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
