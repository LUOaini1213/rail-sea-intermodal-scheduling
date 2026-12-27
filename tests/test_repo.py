"""What is written down must match what was computed: instances, README, web page, no leftovers."""
import json
import re
from pathlib import Path

import build_page
import build_readme
import pytest

from railsea.check import check
from railsea.generator import SIZES, generate, sha256_text

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def read(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def test_instances_are_what_the_generator_makes():
    sums = json.loads((ROOT / "data" / "instances" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    assert len(sums) == 15
    for size in SIZES:
        for s in range(1, 6):
            text = (ROOT / "data" / "instances" / f"{size}_s{s}.json").read_text(encoding="utf-8")
            assert text == generate(size, s).to_json()
            assert sha256_text(text) == sums[f"{size}_s{s}.json"]


def test_readme_is_generated():
    assert (ROOT / "README.md").read_text(encoding="utf-8") == build_readme.render()


def test_page_is_generated():
    assert (ROOT / "index.html").read_text(encoding="utf-8") == build_page.html()


def numbers(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(float(obj))
    return out


def test_every_number_in_the_results_section_exists_in_results():
    """Independent of the builder: every number between the two headings must equal a number stored in
    results/, rounded, or in units of ten thousand yuan. Small counts up to 5 are let through."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    part = text.split("## 结果")[1].split("## 假设和没做到的")[0]
    part = re.sub(r"`[^`]*`|\]\([^)]*\)", " ", part)
    known = set()
    for f in ("static.json", "tradeoff.json", "replan.json", "mutation.json", "rehandle_calibration.json", "rerun_check.json"):
        numbers(read(f), known)
    known |= {8000.0, 960.0}                    # penalty per box that is not planned; 40 yuan x 24 h
    known |= {k / 1e4 for k in list(known)} | {100 * k for k in list(known) if abs(k) <= 1}
    bad = []
    for tok in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", part):
        v = float(tok.replace(",", ""))
        digits = len(tok.split(".")[1]) if "." in tok else 0
        if v > 5 and not any(abs(round(abs(k), digits) - v) < 1e-9 for k in known):
            bad.append(tok)
    assert not bad, bad


def test_no_plan_in_the_results_breaks_a_limit():
    s, r, t = read("static.json"), read("replan.json"), read("tradeoff.json")
    assert all(s["summary"][z]["violations"] == 0 for z in SIZES)
    assert all(a["violations"] == 0 for row in r["rows"] for a in row["answers"].values())
    assert all(x["violations"] == 0 for k in t for x in t[k])


def test_bounds_and_plans_are_in_the_right_order():
    for r in read("static.json")["rows"]:
        lb = r["exact"]["bound"]
        assert lb <= min(r["search_costs"]) + 1e-2, r["instance"]
        assert all(lb <= m["cost"] + 1e-2 for m in r["methods"].values()), r["instance"]
        if r["exact"]["status"] == "optimal":
            assert r["methods"]["exact"]["cost"] <= min(r["search_costs"]) * (1 + 2e-4) + 1e-2


def test_plans_on_the_page_are_legal():
    p = read("page.json")
    inst = json.loads((ROOT / "data" / "instances" / f"{p['instance']}.json").read_text(encoding="utf-8"))
    plan = {i: {"bay": b, "option": o, "moves": m} for i, (b, o, m) in enumerate(p["base"]["plan"])}
    r = check(inst, plan)
    assert r["errors"] == [] and round(r["cost"]) == p["base"]["cost"]
    assert len(p["cases"]) == 12 and all(c[k]["violations"] == 0 for c in p["cases"] for k in ("repair", "search"))


@pytest.mark.parametrize("name", ["README.md", "docs/design.md", "docs/sources.md", "index.html"])
def test_no_private_details(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"[\w.]+@[\w.]+\.\w+|\+65|\+86|C:[/\\]Users", text)
