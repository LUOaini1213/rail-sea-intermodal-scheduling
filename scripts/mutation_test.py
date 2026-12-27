"""Break the code on purpose, one place at a time, and see whether the tests notice.

python scripts/mutation_test.py [--resume | --missed]        writes results/mutation.json
Two bugs of the first round were replaced because they could not change any result: one only made the
bound weaker, the other changed a split that is overwritten a line later (that code is now simpler).
Works in a scratch copy; the repository itself is not touched. Before scoring, a crude control bug is
planted; if the tests do not fail on it, the script stops.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C, S, M, A, R, K, P, G, D, Y = (f"src/railsea/{f}.py" for f in (
    "core", "state", "mip", "alns", "rules", "check", "replan", "generator", "decompose", "replay"))
X = "scripts/run_experiments.py"

MUTANTS = [
    (C, "return max(0.0, opt.arrive_h - g.due_h)", "return max(0.0, opt.arrive_h - g.due_h - 2)", "两小时以内的迟到不算"),
    (C, "return max(0.0, rf + rk * km - tf - tk * km)", "return max(0.0, rf + rk * km)", "公路运费没有减去铁路运费"),
    (C, "2.0 * (bay.d_quay + (bay.d_rail if", "1.0 * (bay.d_quay + (bay.d_rail if", "场内拖运只算单程"),
    (C, 'return {"train": 3, "road": 2, "hold": 1}[opt.kind]', 'return {"train": 2, "road": 2, "hold": 1}[opt.kind]', "少算装上火车的那一次"),
    (C, "first = max(g.release + 1, now)", "first = max(g.release, now)", "箱子还没到就能装车"),
    (C, "if any(rg < rh < og < oh for", "if any(rg < rh < og <= oh for", "同一班车的也算压箱"),
    (S, "self._inbound(g, b, 1)                  # inbound", "self._inbound(g, b, 0)                  # inbound", "放箱时不占用卸船能力"),
    (S, "ok = peak[:, outs - r - 1].T + teu <= self.cap", "ok = peak[:, outs - r - 1].T <= self.cap", "放进贝位时不看自己有多大"),
    (S, "| (self.pay[train] + EPS < self.inst.shipments[g].gross_t * n)", "| False", "不看列车载重"),
    (S, "((self.wag[train] < teu)", "((self.wag[train] < 0)", "不看列车长度"),
    (S, "int(self.lifts[b, t]), int(self.rail[t]), int(", "int(self.lifts[b, t]), int(", "装车时不看装车线能力"),
    (S, "self.under[g] = int((same & (self.rel < r) & (self.out > r) & (self.out < o.out)).sum())", "self.under[g] = 0", "搜索时漏算自己压箱"),
    (M, "m.row(by_g[g.id], [1.0] * len(by_g[g.id]), 1.0, 1.0)", "m.row(by_g[g.id], [1.0] * len(by_g[g.id]), 0.0, 1.0)", "可以不安排某些货"),
    (M, "m.row(idx, ton, hi=k.payload_t)", "pass", "精确模型不看载重"),
    (M, "m.row(idx, teu, hi=2.0 * k.wagons)", "m.row(idx, teu, hi=2.0 * k.wagons + 2)", "列车多出一节"),
    (M, "z[g.id] = m.var(inst.rehandle_cost(g))", "z[g.id] = m.var(inst.rehandle_cost(g), integer=False)", "翻箱变量可以取小数"),
    (M, "m.row(idx, val, hi=float(p.teu))", "m.row(idx, val, hi=float(p.teu) + 2)", "贝位多出两个标准箱"),
    (M, "ready = [(g, c) for g, c in grp if g.release < t]", "ready = [(g, c) for g, c in grp if g.release <= t]", "刚卸下的箱子马上能装"),
    (M, "if load:\n            m.row([c for _, _, c in load], [1.0] * len(load), hi=float(inst.rail_lifts[t]))", "if False:\n            pass", "精确模型不看装车线能力"),
    (M, "m.row(tr_i, tr_v, hi=float(inst.truck_min[t]))", "pass", "精确模型不看集卡"),
    (M, "m.row(idx, val, hi=float(b.lifts[t]))", "pass", "精确模型不看箱区装卸能力"),
    (M, "for h in G if rehandle_rows else ():", "for h in ():", "精确模型不管翻箱"),
    (C, "if g.release < t else 0", "if True else 0", "定装车先后时不看箱子到没到"),
    (A, "if new < best - 1e-6:", "if new > best + 1e-6:", "搜索把更差的当成最好"),
    (A, "back_to(st, best_snap, free)\n", "pass\n", "搜索结束时不回到最好的计划"),
    (R, 'rank = {"train": 0, "road": 1, "hold": 2}', 'rank = {"train": 1, "road": 0, "hold": 2}', "先到先走变成先走公路"),
    (R, "np.argsort(np.array([p.d_quay for p in st.inst.bays])", "np.argsort(-np.array([p.d_quay for p in st.inst.bays])", "先到先走放到最远的贝位"),
    (R, '"due": lambda g: (g.due_h, g.release, g.id)', '"due": lambda g: (g.release, g.due_h, g.id)', "急的先排，其实还是先到先排"),
    (R, '"due_in_ship": lambda g: (g.ship, g.due_h, g.id)', '"due_in_ship": lambda g: (g.ship, g.id)', "同一条船里不看谁更急"),
    (R, '"urgent_cheap": ("due", "first_cheap")', '"urgent_cheap": ("due", "first_near")', "最强的规则没有挑便宜的贝位"),
    (R, "for p in np.argsort(c[i], kind=\"stable\") if cheap_bay", "for p in np.argsort(-c[i], kind=\"stable\") if cheap_bay", "便宜贝位挑成了最贵的"),
    (P, "new.shipments[g].due_h if urgent else st.rel[g]", "st.rel[g]", "聪明版往后推没有让急的先挑"),
    (X, "round(stat.mean(r[k] for r in runs), 4)", "runs[0][k]", "搜索法只报第一个种子"),
    (X, 'if ONLY and RES == ROOT / "results":', "if False:", "只算一部分也能盖掉完整结果"),
    (K, 'if not k["open"] <= t < k["close"]:', 'if not k["open"] <= t <= k["close"]:', "检查程序允许开车后还装"),
    (K, "if used > b[\"teu\"]:", "if used > b[\"teu\"] + 4:", "检查程序放宽贝位"),
    (K, 'if t >= now and q > inst["rail_lifts"][t]:', 'if False:', "检查程序不看装车线"),
    (K, 'if teu > 2 * trains[k]["wagons"]:', 'if teu > 3 * trains[k]["wagons"]:', "检查程序放宽列车长度"),
    (K, 'if r < now and rec["bay"] != old["bay"]:', "if False:", "检查程序允许已到场的箱子换贝位"),
    (K, "if s[0] == b and s[1] < r and r < s[2] < out]", "if s[0] == b and s[1] < r and s[2] < out]", "检查程序把已经走掉的也算压箱"),
    (P, "replace(g, release=g.release + ev.length)", "replace(g, release=g.release + ev.length - 1)", "船晚到的时间少算一段"),
    (P, "        if g.release < now:\n            bay[g.id]", "        if g.release < now - 2:\n            bay[g.id]", "已到场的箱子没有冻结"),
    (P, "return factor * c", "return 0.0", "改动计划不要代价"),
    (P, "if st.bay[h] == plan[g][\"bay\"]:", "if False:", "场内走不了的货留得更久时，后来的货不让位"),
    (P, "moves = {int(t) + late: q for", "moves = {int(t): q for", "列车晚点，装车时间没有跟着往后移"),
    (P, "also[g.id] = rec[\"option\"] ", "pass ", "原定的公路提货时间没有保留"),
    (C, "key=lambda g: (-g.release, -g.id)", "key=lambda g: (g.release, g.id)", "同一列车先装压在下面的"),
    (P, "lifts[t] = sum(plan[i][\"moves\"].get(str(t), 0) for i in partly)", "lifts[t] = 0", "停用时已经在装的货装不完"),
    (G, "2 * ri(BAY_TEU // 6, BAY_TEU * 5 // 12)", "2 * ri(BAY_TEU // 6, BAY_TEU // 2)", "生成器的贝位变大"),
    (G, "due = release * H + travel[dest] + ri(0, 36)", "due = release * H + travel[dest] + ri(0, 48)", "生成器的要求时间变松"),
    (D, "m.var(min(inst.static_cost(g, o, p) for p in inst.bays))", "m.var(max(inst.static_cost(g, o, p) for p in inst.bays))", "第一步不再是下界"),
    (Y, "self.moves += 1", "self.moves += 0", "逐箱模拟不数翻箱"),
    (Y, "blockers = [self.stacks[i].pop() for _ in range(depth)]", "blockers = [self.stacks[i].pop() for _ in range(max(0, depth - 1))]", "逐箱模拟少搬一个"),
]
# quick files first, so that a noticed bug costs seconds rather than a full run
ORDER = [f"tests/test_{n}.py" for n in ("check", "rules", "replay_decompose", "repo", "replan", "models")]
CONTROL = (C, '"cost": round(cost, 4),', '"cost": -1.0,', "对照：成本永远是 -1")


def plant(work: Path, rel: str, old: str, new: str) -> str:
    src = (work / rel).read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise SystemExit(f"pattern found {src.count(old)} times in {rel}: {old!r}")
    (work / rel).write_text(src.replace(old, new), encoding="utf-8", newline="\n")
    return src


def passes(work: Path) -> bool:
    env = {**os.environ, "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", *ORDER], cwd=work, capture_output=True, text=True,
                       timeout=900, env=env, encoding="utf-8", errors="replace")
    return r.returncode == 0


def main() -> int:
    out = ROOT / "results" / "mutation.json"
    part = ROOT / "results" / "_cache" / "mutation_part.json"
    done = json.loads(part.read_text(encoding="utf-8")) if part.exists() and "--resume" in sys.argv else {}
    if "--missed" in sys.argv:          # after adding tests: try only the ones that got away
        done = {k: v for k, v in json.loads(part.read_text(encoding="utf-8")).items() if v}
    kept = {what for _, _, _, what in MUTANTS if what in done}
    tmp = Path(tempfile.mkdtemp(prefix="railsea_mut_"))
    try:
        work = tmp / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "_cache", "__pycache__", ".venv"))
        for rel, old, _, _ in MUTANTS + [CONTROL]:
            if (work / rel).read_text(encoding="utf-8").count(old) != 1:
                raise SystemExit(f"pattern not found exactly once in {rel}: {old!r}")
        if not passes(work):
            print("the tests fail before anything is broken; stopping")
            return 2
        src = plant(work, *CONTROL[:3])
        control = not passes(work)
        (work / CONTROL[0]).write_text(src, encoding="utf-8", newline="\n")
        if not control:
            print("the tests did not notice the control bug; stopping")
            return 2
        for i, (rel, old, new, what) in enumerate(MUTANTS, 1):
            if what not in done:
                src = plant(work, rel, old, new)
                try:
                    done[what] = not passes(work)
                except subprocess.TimeoutExpired:
                    done[what] = True
                (work / rel).write_text(src, encoding="utf-8", newline="\n")
                part.parent.mkdir(exist_ok=True)
                part.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            print(f"{i:2d} {'caught' if done[what] else 'MISSED'} {rel}: {what}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rows = [{"file": rel, "bug": what, "caught": done[what]} for rel, _, _, what in MUTANTS]
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    first = old.get("first_round") or {"caught": sum(r["caught"] for r in rows),
                                       "missed": [r["bug"] for r in rows if not r["caught"]]}
    out.write_text(json.dumps({"planted": len(rows), "caught": sum(r["caught"] for r in rows), "control_caught": control,
                               "first_round": first,
                               "last_run": {"tried": len(rows) - len(kept), "kept_from_earlier_runs": len(kept)},
                               "missed": [r["bug"] for r in rows if not r["caught"]], "rows": rows},
                              ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"caught {sum(r['caught'] for r in rows)} of {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
