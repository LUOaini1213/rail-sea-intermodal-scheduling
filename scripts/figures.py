"""Trade-off chart for the README: python scripts/figures.py  ->  docs/img/tradeoff.png"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC") if f in have),
                                       "sans-serif")
    rows = json.loads((ROOT / "results" / "tradeoff.json").read_text(encoding="utf-8"))["late"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    for ax, size, name in zip(axes, ("small", "medium"), ("小档 5 个算例合计（精确模型）", "中档 5 个算例合计（搜索法）")):
        rs = [r for r in rows if r["size"] == size]
        x, y = [r["late_box_h"] for r in rs], [r["operating_cost"] / 1e4 for r in rs]
        ax.plot(x, y, color="#257de0", lw=2, marker="o", ms=7, mec="white", mew=1.5)
        near = 0.03 * (max(x) - min(x))
        groups = []                             # one label for points that lie on top of each other
        for r, a, b in zip(rs, x, y):
            if groups and abs(groups[-1][1] - a) <= near:
                groups[-1][0].append(r["value"])
            else:
                groups.append([[r["value"]], a, b])
        for values, a, b in groups:
            ax.annotate("、".join(map(str, values)) + " 元", (a, b),
                        xytext=(-14, -19) if 20 in values else (8, 7), textcoords="offset points", fontsize=10,
                        color="#191919", fontweight="bold" if 40 in values else "normal")
        ax.set_title(name, fontsize=12, loc="left", color="#191919")
        ax.set_xlabel("迟到箱时（每个箱子晚到的小时数之和）", fontsize=10, color="#666666")
        ax.set_ylabel("迟到以外的可控成本（万元）", fontsize=10, color="#666666")
        ax.grid(color="#eeeeea")
        ax.set_axisbelow(True)
        ax.margins(x=0.12, y=0.16)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "tradeoff.png")


if __name__ == "__main__":
    main()
