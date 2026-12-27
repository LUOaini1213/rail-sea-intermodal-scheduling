"""Put the precomputed plans into the page template: python scripts/build_page.py  ->  index.html"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZE_CN = {"small": "小（5 个）", "medium": "中（5 个）", "large": "大（5 个）"}


def html() -> str:
    page = json.loads((ROOT / "results" / "page.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results" / "static.json").read_text(encoding="utf-8"))["summary"]
    wan = lambda v: f"{v / 1e4:.1f}"
    page["totals"] = [[SIZE_CN[s], *(wan(summary[s]["total_cost"][m]) for m in ("first_come", "greedy", "urgent_near", "urgent_cheap", "search", "exact")),
                       wan(summary[s]["total_bound"]), f"{summary[s]['proven_optimal']} 个"] for s in SIZE_CN]
    text = (ROOT / "scripts" / "page_template.html").read_text(encoding="utf-8")
    data = json.dumps(page, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return text.replace("/*DATA*/", data)


if __name__ == "__main__":
    (ROOT / "index.html").write_text(html(), encoding="utf-8", newline="\n")
    (ROOT / ".nojekyll").write_text("", encoding="utf-8")
    print("index.html written")
