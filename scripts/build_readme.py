"""Write README.md from results/: python scripts/build_readme.py

No number in the results section is typed by hand. Sentences that depend on how a comparison came
out are chosen from the numbers, so they cannot contradict the tables.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("small", "medium", "large")
CN = {"small": "小", "medium": "中", "large": "大"}
RULE = {"first_come": "先到先走", "greedy": "逐票挑便宜", "urgent_near": "急的先排，近岸贝位", "urgent_cheap": "急的先排，便宜贝位"}
METHOD = {**RULE, "two_step": "两步法，不搜索", "search": "两步法加搜索", "exact": "精确模型"}
KIND = {"ship": "船晚到", "train": "列车晚点", "block": "箱区停用", "all": "合计"}


def read(name: str):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def n0(v) -> str:
    return f"{round(v):,}"


def table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def verdicts(S: dict, R: dict) -> list:
    """The six failure rules of docs/design.md, applied to the results."""
    s, r = S["summary"], R["summary"]
    cc = s["cross_check"]
    bad = sum(s[z]["violations"] for z in SIZES) + sum(a["violations"] for x in R["rows"] for a in x["answers"].values())
    gap = [s[z]["search_gap_to_proven_pct"] for z in SIZES if s[z]["search_gap_to_proven_pct"] is not None]
    big = s["large"]["saving_vs_greedy_pct"]["search"]
    pairs = [(z, r[f"{z}_all"]) for z in SIZES]
    cheaper = all(x["search_1"]["extra_cost"] < x["repair"]["extra_cost"] for _, x in pairs)
    moved = lambda a: a["boxes_changed_way"] + a["boxes_changed_bay"]
    calm = all(moved(x["search_1"]) <= 3 * moved(x["repair"]) for _, x in pairs)
    rho = s["rehandle_rank_correlation"]["model_vs_level_replay"]
    return [
        ("所有方案都通过检查程序", bad == 0, f"违反 {bad} 处"),
        ("精确模型和 CP-SAT、枚举、COPT 一致", cc["cpsat_equal"] == cc["instances"] == cc["copt_equal"],
         f"CP-SAT {cc['cpsat_equal']} 个、COPT {cc['copt_equal']} 个，共 {cc['instances']} 个；枚举在测试里"),
        ("搜索法比已证明的最优值平均不差过 3%", max(gap) <= 3, "平均差 " + "、".join(f"{g}%" for g in gap)),
        ("大档上搜索法比逐票挑便宜至少省 3%", big >= 3,
         f"省 {big}%；和后来补的最强规则比，省 {s['large']['saving_vs_urgent_cheap_pct']['search']}%"),
        ("重新优化平均比只往后推便宜，改动不超过它的 3 倍", cheaper and calm, "三档分别看，见上表"),
        ("翻箱估计和逐箱模拟的等级相关不低于 0.6", rho >= 0.6, f"相关系数 {rho}，只看小档和中档是 {s['rehandle_rank_correlation']['small_and_medium_only']}"),
    ]


def render() -> str:
    S, W, R = read("static.json"), read("tradeoff.json"), read("replan.json")
    M, K, E = read("mutation.json"), read("rehandle_calibration.json"), read("rerun_check.json")
    s, r = S["summary"], R["summary"]
    hours = sum(read("timing.json")["seconds"].values()) / 3600
    cfg_hold = json.loads((ROOT / "data" / "instances" / "small_s1.json").read_text(encoding="utf-8"))["params"]["hold_per_box"]
    mid, big, small = s["medium"], s["large"], s["small"]

    C = s["rehandle_rank_correlation"]
    rho = C["model_vs_level_replay"]

    t_cost = table(
        ["档", "箱数", *METHOD.values(), "理论下界"],
        [[CN[z], n0(s[z]["boxes"]), *(n0(s[z]["total_cost"][m]) for m in METHOD), n0(s[z]["total_bound"])] for z in SIZES])
    t_save = table(
        ["档", *(f"比“{RULE[b]}”" for b in RULE), "和最后这条比，各算例最少到最多"],
        [[CN[z], *(f"{s[z][f'saving_vs_{b}_pct']['search']}%" for b in RULE),
          "{}% 到 {}%".format(*s[z]["search_saving_range_pct"]["urgent_cheap"])] for z in SIZES])
    t_gap = table(
        ["档", "证明最优", "搜索法比最优值高（平均）", "搜索法比理论下界高（平均）", "最差的一个算例", "精确模型给的计划比下界高（最差）"],
        [[CN[z], f"{s[z]['proven_optimal']} / {s[z]['instances']}",
          "没有可比的" if s[z]["search_gap_to_proven_pct"] is None else f"{s[z]['search_gap_to_proven_pct']}%",
          f"{s[z]['search_gap_to_bound_pct']}%", f"{s[z]['search_gap_to_bound_worst_pct']}%",
          f"{s[z]['exact_gap_to_bound_worst_pct']}%"] for z in SIZES])
    t_what = table(
        ["档", "方法", "迟到箱时", "走公路的箱", "场内公里", "用电（千瓦时）", "估计翻箱", "逐箱模拟翻箱", "模拟：看发车时间堆"],
        [[CN[z], METHOD[m], n0(s[z][m]["late_box_h"]), n0(s[z][m]["road_boxes"]), n0(s[z][m]["yard_km"]), n0(s[z][m]["kwh"]),
          n0(s[z][m]["rehandles"]), n0(s[z][m]["replay_level"]), n0(s[z][m]["replay_careful"])]
         for z in SIZES for m in ("first_come", "greedy", "urgent_cheap", "search")])

    late = [x for x in W["late"] if x["size"] == "small"]
    late_m = [x for x in W["late"] if x["size"] == "medium"]
    step = {x["value"]: x.get("paid_per_late_hour_saved") for x in late_m}
    t_late = table(
        ["迟到单价（元每箱每小时）", "小档迟到箱时", "小档其余成本", "中档迟到箱时", "中档其余成本", "中档走公路的箱"],
        [[a["value"], n0(a["late_box_h"]), n0(a["operating_cost"]), n0(b["late_box_h"]), n0(b["operating_cost"]), n0(b["road_boxes"])]
         for a, b in zip(late, late_m)])
    en = [x for x in W["energy"] if x["size"] == "small"]
    en_m = [x for x in W["energy"] if x["size"] == "medium"]
    t_en = table(
        ["电价放大几倍", "小档用电", "小档可控成本（按原单价）", "中档用电", "中档可控成本（按原单价）"],
        [[a["value"], n0(a["kwh"]), n0(a["cost_at_base_weights"]), n0(b["kwh"]), n0(b["cost_at_base_weights"])] for a, b in zip(en, en_m)])

    def line(z, k):
        x = r[f"{z}_{k}"]
        a, b = x["repair"], x["search_1"]
        return [CN[z], KIND[k], x["events"], n0(a["extra_cost"]), n0(b["extra_cost"]), f"{b['cheaper']} / {b['equal']} / {b['dearer']}",
                n0(b["median_saving"]), f"{n0(a['boxes_changed_way'])}，{n0(b['boxes_changed_way'])}",
                f"{n0(a['boxes_changed_bay'])}，{n0(b['boxes_changed_bay'])}", f"{a['hold_boxes']}，{b['hold_boxes']}"]

    t_re = table(["档", "异常", "次数", "只往后推多花", "重新优化多花", "更便宜 / 一样 / 更贵", "省钱的中位数", "换走法的箱数（前者，后者）", "换贝位的箱数（前者，后者）", "没排上的箱（前者，后者）"],
                 [line(z, k) for z in SIZES for k in ("ship", "train", "block", "all")])
    t_f = table(["档", "改动费", "平均多花", "换走法的箱数", "换贝位的箱数"],
                [[CN[z], {0: "不收", 1: "1 倍", 4: "4 倍"}[f], n0(r[f"{z}_all"][f"search_{f}"]["extra_cost"]),
                  n0(r[f"{z}_all"][f"search_{f}"]["boxes_changed_way"]), n0(r[f"{z}_all"][f"search_{f}"]["boxes_changed_bay"])]
                 for z in SIZES for f in (0, 1, 4)])
    v = verdicts(S, R)
    late_fix = "勉强达到，事后改过"             # the last rule only passed after the replay was changed
    t_v = table(["事先定的标准", "结果", "数字"],
                [[a, "没达到" if not ok else late_fix if a.startswith("翻箱") else "达到", c] for a, ok, c in v])
    failed = [a for a, ok, _ in v if not ok]
    fail_text = ("前五条达到了。最后一条是看过结果、改过模拟办法以后才勉强过线的，不能算数，见上面翻箱那一段。" if not failed else "没达到的：" + "；".join(failed) + "。")
    sm = r["small_all"]
    neg = min(R["rows"], key=lambda x: x["answers"]["search_1"]["extra_cost"])
    worst = max(R["rows"], key=lambda x: x["answers"]["search_1"]["extra_cost"] - x["answers"]["repair"]["extra_cost"])
    worst_d = worst["answers"]["search_1"]["extra_cost"] - worst["answers"]["repair"]["extra_cost"]

    strong = {z: s[z]["saving_vs_urgent_cheap_pct"]["search"] for z in SIZES}
    first = {z: s[z]["saving_vs_first_come_pct"]["search"] for z in SIZES}
    if any(s[z]["strongest_rule"] != "urgent_cheap" for z in SIZES):
        raise SystemExit("the text below names urgent_cheap as the strongest rule; that is no longer true")
    grid = {z: s[z]["rule_grid"] for z in SIZES}
    far = big["worst_instance"]
    seeds = far["seeds_above_bound_pct"]
    free, paid = (r["medium_all"][f"search_{f}"]["extra_cost"] for f in (0, 1))
    fee_text = (f"\n中档不收改动费，反而比收 1 倍多花（{n0(free)} 对 {n0(paid)}）。按理说，不收费时能选的更多，最好的计划只会更便宜；"
                "但搜索不保证找到最好的，次数又一样多，能选的多了，反而停在了稍差的计划上。\n" if free > paid else "")
    urgent = {z: r[f"{z}_all"]["repair_urgent"]["extra_cost"] for z in SIZES}
    plain = {z: r[f"{z}_all"]["repair"]["extra_cost"] for z in SIZES}
    calm = [r[f"{z}_nothing_happened"] for z in SIZES]
    control_text = ("- 对照：什么都没发生，只把公布的计划再搜索一遍，"
                    + ("15 个算例的成本都没有变。所以上表省下的钱来自重排本身，不是因为多搜索了一遍。" if not any(calm) else
                       f"成本平均变化 {n0(calm[0])}（小档）、{n0(calm[1])}（中档）、{n0(calm[2])}（大档）元。这部分不能算成重排的功劳，要从上表的差距里扣掉。"))
    worst_text = (f"- 重新优化也有不如只往后推的时候：最差一次贵 {n0(worst_d)} 元（不含改动费）。它优化的是“成本加改动费”，会为了少改动而多花一点。"
                  if worst_d > 1 else f"- {len(R['rows'])} 次异常里，重新优化（改动费 1 倍）没有一次比只往后推更贵；但平均值受少数几次大的影响，看中位数更稳。")

    return f"""# 铁水联运调度：船到堆场到班列

这个项目给港口铁路场站排计划：一批集装箱卸船以后，坐哪一班列车或改走公路、在堆场放哪个贝位、每两小时装几箱；船晚到、列车晚点、箱区停用时再重排。
在 15 个合成算例上，和试过的简单规则里最强的一条（客户要得急的先排，坐第一班有位置的车，放最便宜的贝位）比，可控成本少 {strong['small']}%（小档）、{strong['medium']}%（中档）、{strong['large']}%（大档）；和“先到先走、就近堆放”比，少 {first['small']}%、{first['medium']}%、{first['large']}%。小档和中档的 {small['instances'] + mid['instances']} 个算例里有 {small['proven_optimal'] + mid['proven_optimal']} 个证明了最优（误差 0.1% 以内）。
最大的局限：算例全是程序生成的，运费和单价多数是假设，没有任何港口的真实数据。

个人学习项目，用 AI 编程工具完成。泊位和岸桥怎么排不在这里，当作已知输入。

**[打开网页看重排前后](https://luoaini1213.github.io/rail-sea-intermodal-scheduling/)**（下载后双击 `index.html` 也能开，不用联网）

![网页截图](docs/img/page.png)

## 回答四个问题

1. **坐哪班车。** 每票货（同一客户的一组箱子，不拆开）在“某一班列车、公路、没排上”里选一个。列车有节数、载重和开车时间的限制。
2. **放哪个贝位。** 贝位有空间限制；离岸边和装车线的距离算钱；后来的货压在先走的货上面，要算翻箱的钱。
3. **设备够不够。** 每两小时，箱区装卸机、装车线装卸机、场内集卡都有上限，卸船优先。
4. **出了异常怎么改。** 已经到场的箱子不换贝位，装了一半的货不换车，其余的重新排，每改动一箱都要付改动费。

## 名词

| 词 | 意思 |
|---|---|
| 可控成本 | 会随计划变的钱：迟到、公路比铁路多花的运费、场内拖运、翻箱、用电。铁路基本运费不算，因为怎么排都要付 |
| 迟到箱时 | 每个箱子比客户要求晚几小时，全部加起来 |
| 标准箱 | 20 英尺箱算 1 个，40 英尺箱算 2 个。一节平车装 2 个标准箱 |
| 贝位 | 堆场里的一小段，6 排 4 层 |
| 翻箱 | 要取的箱子被压住，先把上面的挪开 |
| 理论下界 | 放宽一部分限制后算出的最低成本，任何计划都不可能比它更低 |

## 方法

**精确模型**（`src/railsea/mip.py`）。整数规划：把每个“选不选”写成 0 或 1，把限制写成不等式，让求解器找最便宜的组合，并证明没有更便宜的。用 HiGHS 求解。

**两步法加搜索**（`src/railsea/decompose.py`、`src/railsea/alns.py`）。先用一个小整数规划只定每票坐哪班车，再逐票放进贝位，然后反复“拿出几票，再放回去”，变好就留下，偶尔也留下稍差的，免得卡住。哪种拿法、放法管用就多用。这叫自适应大邻域搜索，代码是在这个仓里从头写的。

**四条简单规则**（`src/railsea/rules.py`）。都是一票一票往下排，排了就不回头：

| 规则 | 先排谁 | 坐什么 | 放哪里 |
|---|---|---|---|
| 先到先走 | 先卸船的 | 第一班有位置的车，没有就走公路 | 离岸边最近的空贝位 |
| 逐票挑便宜 | 先卸船的 | 当时最便宜的走法 | 和走法一起挑最便宜的 |
| 急的先排，近岸贝位 | 客户要得最早的，不分船 | 第一班有位置的车，没有就走公路 | 离岸边最近的空贝位 |
| 急的先排，便宜贝位 | 客户要得最早的，不分船 | 第一班有位置的车，没有就走公路 | 对这票货最便宜的贝位 |

后两条是看过第一轮结果以后补的：前两条不看客户要求的时间，作对照太弱。四条都是写出来作比较的，不代表某个港口现在的水平。

**检查**。`src/railsea/check.py` 不引用任何求解代码，从原始数据重新算每条限制和每一项钱；`src/railsea/replay.py` 把每个计划逐箱堆一遍，数真正发生的翻箱；`src/railsea/cpsat.py` 用另一套写法再建一次模；很小的算例把所有组合都试一遍。

模型、参数、比较办法和“什么情况算失败”写在 [docs/design.md](docs/design.md)，在看优化结果之前提交；后来改过的地方也列在那里。

## 结果

每档 5 个算例，全部合成。搜索法每个算例跑 5 个随机种子，下面用的是平均值。金额单位是元，是 5 个算例的合计。

### 正常情况

{t_cost}

两步法加搜索的可控成本，比每条规则少：

{t_save}

最强的规则在有的算例上几乎一样好，中档和大档最少的都只差 {mid['search_saving_range_pct']['urgent_cheap'][0]}%。另外把三种先后（先卸船的、最急的、一条船一条船里最急的）和三种挑法全部配了一遍，共 {grid['small']['rules']} 种：和每一档里最好的那种比，搜索法省 {grid['small']['search_saving_pct']}%、{grid['medium']['search_saving_pct']}%、{grid['large']['search_saving_pct']}%。

离最优有多远：

{t_gap}

- “证明最优”是指求解器给出的计划和理论下界差不到 0.1%（小档差不到百万分之一）。
- 小档和中档用完整的精确模型。大档的翻箱限制太多，模型太重，所以去掉翻箱限制再解：下界仍然成立，但它自己给出的计划不好（最差比下界高 {big['exact_gap_to_bound_worst_pct']}%），大档应当用搜索法。
- 先定车次再搜索，和直接从“逐票挑便宜”出发搜索比（同样的次数、同一个随机种子）：大档 {big['instances']} 个算例里前者好 {big['two_step_start_better']} 个、差 {big['two_step_start_worse']} 个，合计 {n0(big['search_seed0_total'])} 对 {n0(big['search_from_greedy_total'])}；中档好 {mid['two_step_start_better']} 个、差 {mid['two_step_start_worse']} 个，合计 {n0(mid['search_seed0_total'])} 对 {n0(mid['search_from_greedy_total'])}。{"也就是说，第一步主要是避免偶尔陷在差的车次里，并不是每次都更好。" if big['two_step_start_worse'] + mid['two_step_start_worse'] else ""}
- 只做两步法、不搜索，大档比最强的规则少 {big['saving_vs_urgent_cheap_pct']['two_step']}%，加上搜索是 {strong['large']}%。
- 搜索也有失手的时候。离下界最远的是 {far['instance']}：五个随机种子里最差的一个比下界高 {seeds[-1]}%，另外四个也高 {seeds[0]}% 到 {seeds[-2]}%。
- 车够用的时候，简单规则就挺好：小档有一个算例，搜索法比先到先走只省 {small['search_saving_range_pct']['first_come'][0]}%。
- 交叉核对：小档 {s['cross_check']['instances']} 个算例，另一套模型（CP-SAT）的最优值 {s['cross_check']['cpsat_equal']} 个一致，同一个模型交给 COPT 有 {s['cross_check']['copt_equal']} 个一致。

钱省在哪里（搜索法是 5 个种子的平均）：

{t_what}

最强的规则已经让急的货先走了。搜索法再省下的，主要是少走公路：中档走公路的箱子从 {n0(mid['urgent_cheap']['road_boxes'])} 个降到 {n0(mid['search']['road_boxes'])} 个，大档从 {n0(big['urgent_cheap']['road_boxes'])} 个降到 {n0(big['search']['road_boxes'])} 个，迟到也少一些。

**翻箱这一项不拿来当成果。** 逐箱模拟里，大档搜索法平均翻 {n0(big['search']['replay_level'])} 次，比先到先走的 {n0(big['first_come']['replay_level'])} 次少，却比最强的简单规则（{n0(big['urgent_cheap']['replay_level'])} 次）多。

模型的估计也不够准。{C['plans']} 个计划里，它和逐箱模拟的等级相关是 {rho}，刚过事先定的 0.6，但这个数靠不住：

- 它是看过结果、改过模拟办法和装车先后以后才到的。改之前，小档和中档的 {C['small_and_medium_plans']} 个计划只有 {C['small_and_medium_before_the_changes']}；改之后，只看小档和中档也只有 {C['small_and_medium_only']}。
- {C['plans']} 个计划里有 {C['plans_with_estimate_zero']} 个的估计值是 0，相关系数由剩下的少数几个决定，不稳。

主要原因是模型假设一票货一直压到开车才离开，其实常常提前几个小时就装走了。事后把同一个估法改成按实际装车时间算，相关升到 {C['with_loading_times']}，说明下一步应当把装车时间放进这条限制里。

另外，模型里“压在上面的货有 {K['used_share']} 的箱子要挪一次”，随机贝位的逐箱模拟是 {K['fit']['share']:.2f}，司机按“哪摞矮放哪摞”堆。如果司机放箱时会看每箱几点走，这个比例只有 {K['careful_stacking']['share']:.2f}：在模拟里，让司机看得到发车时间，比靠排计划减少翻箱管用得多。

### 时效和成本怎么取舍

迟到单价是假设，所以从 0 试到 320：

{t_late}

![权衡曲线](docs/img/tradeoff.png)

最上面两行说明：只要给迟到定一点点价钱（10 元），中档的迟到就从 {n0(late_m[0]['late_box_h'])} 降到 {n0(late_m[1]['late_box_h'])} 箱时，其余成本几乎不变，这是白赚的。再往下，每少迟到一小时就要多花真金白银，主要是改走公路。

怎么选：看相邻两行，多花的钱除以少迟到的箱时，就是“少迟到一个箱时要付多少钱”。愿意付的钱比它高，就往下走一行。中档从 20 元到 40 元这一步，每少迟到一个箱时要付 {step[40]} 元，40 到 80 元是 {step[80]} 元，80 到 160 元是 {step[160]} 元：40 元还在平缓的一段，真正变陡在 80 到 160 元之间。本项目用 40 元，相当于一个箱子晚一天罚 960 元，是假设。中档用搜索法算，不保证每个点都最优。

把电价放大，看能不能省电：

{t_en}

用电只算场内集卡和装卸机。电价放大到 {en[-1]['value']} 倍，用电几乎不变：每箱进场、出场、装车的次数是固定的，集卡少跑路这件事，按每公里的费用已经压到底了。所以在这个模型里，靠排计划省不出多少场内用电。

### 出了异常怎么改

先有一份公布的计划（搜索法，第 1 个随机种子），再发生一次异常。“只往后推”是能照旧的照旧，赶不上的坐下一班有空位的车，再不行走公路，不和别的货换位置。“多花”是和公布的计划比，不含改动费，是每次异常的平均值。没排上的箱每箱罚 {n0(cfg_hold)} 元，会把平均值拉高。

{t_re}

改动费高低的影响（三种异常合在一起）：

{t_f}
{fee_text}
- “只往后推”也试过一个更聪明的版本：走不了的货，急的先挑，各挑最便宜的走法。平均多花 {n0(urgent['small'])}（小档）、{n0(urgent['medium'])}（中档）、{n0(urgent['large'])}（大档）元，原来的是 {n0(plain['small'])}、{n0(plain['medium'])}、{n0(plain['large'])}，没有明显变好，所以上表仍用原来的。
- 小档 {sm['events']} 次异常同时用精确模型重排：{sm['exact_proven']} 次证明最优，搜索法有 {sm['search_equals_exact']} 次和它一样，最差一次多 {n0(sm['search_minus_exact_worst'])} 元。
{control_text}
- “多花”可以是负数：最低的一次是 {n0(neg['answers']['search_1']['extra_cost'])} 元（{neg['instance']}，{KIND[neg['kind']]}）。列车晚开时，后到的货有时反而赶得上。
{worst_text}

### 事先定的失败标准

{t_v}

{fail_text}

### 测试

`python -m pytest`，不联网。故意改坏 {M['planted']} 处关键代码，测试抓住 {M['caught']} 处；第一轮 {M['first_round']['planted']} 处里抓住 {M['first_round']['caught']} 处，{M['first_round']['note_cn']}。补对照规则时新加或改写了 {M['last_run']['tried']} 处并试过，其余 {M['last_run']['kept_from_earlier_runs']} 处沿用上一轮的结果（`results/mutation.json`）。重算核对：{E['text_cn']}

## 假设和没做到的

- 全部算例是合成的。只有列车最多 55 节和 3000 吨、两种设备每小时用电来自公开资料，出处和核对情况见 [docs/sources.md](docs/sources.md)。其余单价、运费、速度、箱重分布都是假设。
- 所有船几点到、每票货几点卸下、客户几点要，排计划时都已经知道。“急的先排”也用到了这一点：后到的船上的急货，会先把列车上的位置占住。
- 公路提货只有两个时间可选：卸船后第 2 个和第 6 个时段，也就是大约 4 小时和 12 小时以后。
- 列车和卡车都按每小时 50 公里算，列车另加 4 小时编组和交接。
- 箱区停用时，已经装了一部分的货仍然会装完，停用只管其余的货。
- 20 英尺和 40 英尺的箱子可以放在同一个贝位里。逐箱模拟在没有别的位置时，会让两种箱子叠在一摞；实际上 20 英尺箱不能压在 40 英尺箱上面，真实情况会更紧一些。
- 一票货不拆开；一票货从卸船到列车开走一直占着贝位；翻箱不占设备能力。前两条会让计划偏保守，最后一条偏乐观。
- 卸船时间固定，不和泊位、岸桥一起优化。装车线够不够停几列车没有检查，列车晚点后两列车可能需要同一条线。
- 能耗不含公路长途的油耗，所以不能拿它说哪个计划更低碳。
- 每次只发生一种异常，而且影响多久事先知道。
- 每档只有 5 个算例，百分比会随算例变。

## 自己重算

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows 是 .venv\\Scripts\\pip
.venv/bin/pip install -r requirements-optional.txt # 可选：COPT，只用来核对最优值
.venv/bin/python -m pytest                         # 一分钟左右
.venv/bin/python scripts/quick_check.py            # 几分钟：重算小档，和 results/ 对一遍，不改任何文件
.venv/bin/python scripts/run_all.py                # 几个小时：重算全部结果、图、网页和本说明
```

`run_all.py` 在这台笔记本上各步用时合计约 {hours:.1f} 小时（当时还有别的程序在抢处理器，`results/timing.json`）。中断了可以加 `--resume` 接着跑。只想重算一部分，用 `scripts/run_experiments.py --only small --out 某个文件夹`；不加 `--out` 会拒绝运行，免得盖掉完整结果。脚本不用先设环境变量。

求解器按节点数停，搜索按次数停，不按时间停，所以换台机器结果也应当一样；另设了很宽的时间上限（`results/static.json` 里的 config）。

## English summary

A study project on rail-sea intermodal planning after unloading: which train (or road) each shipment takes, which yard bay it is stored in, and how many boxes are loaded per two-hour period, with limits on wagons, train weight, bay space, yard machines and trucks. An integer program (HiGHS) is compared with a two-step heuristic with adaptive large neighbourhood search and with four simple rules; an independent checker, a second model (CP-SAT) and full enumeration on tiny cases verify the results.

On 15 synthetic instances (5 per size) the heuristic lowers controllable cost by {strong['small']}% (12 shipments), {strong['medium']}% (40) and {strong['large']}% (120) against the strongest simple rule tried (earliest wanted time first, first train with room, cheapest bay), and by {first['small']}%, {first['medium']}% and {first['large']}% against first come, first served. It is on average {small['search_gap_to_proven_pct']}% and {mid['search_gap_to_proven_pct']}% above the proven optima of the small and medium sizes, and {big['search_gap_to_bound_pct']}% above the lower bound at the large size, where optimality is not proven. After a late ship, a late train or a closed yard block, re-optimising with a price on every change costs {n0(r['medium_all']['search_1']['extra_cost'])} yuan extra on average at the medium size, against {n0(r['medium_all']['repair']['extra_cost'])} for simply pushing shipments back.

All instances are generated, most prices are assumptions, and no port's real data is used.

## 许可

代码 MIT。COPT 是可选的核对工具，版权归 Cardinal Operations, LLC，不随本仓分发。
"""


if __name__ == "__main__":
    (ROOT / "README.md").write_text(render(), encoding="utf-8", newline="\n")
    print("README.md written")
