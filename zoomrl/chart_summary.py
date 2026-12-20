"""Recompute the five chart comparisons from local predictions, without inference."""
import csv
import json
from pathlib import Path

from .rl_metrics import csvout
from .sft_base_report import cluster_pair

REPORTS = Path("reports")
MODELS = ("base", "sft", "grpo")


def table(name):
    with (REPORTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def v1_validation():
    base = {r["id"]: r for r in table("sft_base_dev/paired.csv")}
    pairs = table("chart_grpo/paired.csv")
    assert len(base) == len(pairs) == len({r["id"] for r in pairs}) == 888
    for r in pairs:
        b = base[r["id"]]
        assert all(b[k] == r[k] for k in ("source", "op", "answer"))
        yield dict(q=r, base=dict(correct=int(b["greedy_correct"]), calls=int(b["model_calls"])),
                   **{m: dict(correct=int(r[m + "_correct"]), calls=int(r[m + "_calls"]))
                      for m in ("sft", "grpo")})


def v1_test(panel):
    for r in table("generalization/paired.csv"):
        if r["panel"] == panel:
            yield dict(q=r, **{m: dict(correct=int(r[m + "_greedy_correct"]),
                                       calls=int(r[m + "_greedy_calls"])) for m in MODELS})


def v2_validation(panel):
    assert panel in ("dev", "native_dev")
    data = Path("data/public-cache/chart_mix_v2") / (panel + ".jsonl")
    rows = [dict(q=dict(id=q["sample_id"], source=q["source"]))
            for q in map(json.loads, data.read_text(encoding="utf-8").splitlines())]
    for m in MODELS:
        path = Path("runs/mix-v2/validation") / m / (panel + ".json")
        result = json.loads(path.read_text(encoding="utf-8"))
        for entry, pred in zip(rows, result["rows"], strict=True):
            assert pred["id"] == entry["q"]["id"]
            entry[m] = dict(correct=int(pred["correct"]), calls=len(pred["calls"]))
    return rows


def compare(version, label, rows, expected):
    assert len({e["q"]["id"] for e in rows}) == len(rows)
    stats = cluster_pair(rows, "grpo", "sft", nboot=5000)
    for key in ("n", "charts", "win", "loss", "pp", "lo", "hi"):
        if float(expected[key]) != stats[key]:
            raise ValueError((label, key, expected[key], stats[key]))
    out = {"版本": version, "评测集": label, "题数": stats["n"], "图数": stats["charts"]}
    for m, name in zip(MODELS, ("基座", "SFT", "SFT+GRPO")):
        n = sum(e[m]["correct"] for e in rows)
        out[name + "答对"] = n
        out[name + "准确率"] = f"{n / len(rows):.2%}"
        out[name + "放大总次数"] = sum(e[m]["calls"] for e in rows)
    out.update({"GRPO相对SFT改对": stats["win"], "GRPO相对SFT改错": stats["loss"],
                "净增题数": stats["win"] - stats["loss"], "变化_百分点": stats["pp"],
                "配对95%下界_百分点": stats["lo"], "配对95%上界_百分点": stats["hi"]})
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable data checks.")
    dev = next(r for r in table("chart_grpo/effects.csv") if r["mode"] == "greedy")
    data = [compare("V1", "同类验证", list(v1_validation()), dev)]
    tests = {r["panel"]: r for r in table("generalization/effects.csv")
             if (r["subset"], r["new"], r["old"]) == ("all", "grpo_greedy", "sft_greedy")}
    for panel, label in [("heldout", "同模板新图测试"), ("fresh", "新增 ChartQA 原题测试子集")]:
        data.append(compare("V1", label, list(v1_test(panel)), tests[panel]))
    validation = {r["panel"]: r for r in table("chart_mix_v2/paired.csv")
                  if (r["new"], r["old"]) == ("grpo", "sft")}
    for panel, label in [("native_dev", "ChartQA 原题验证"), ("dev", "混合题验证")]:
        data.append(compare("V2", label, v2_validation(panel), validation[panel]))
    csvout(REPORTS / "chart_summary.csv", data)


if __name__ == "__main__":
    main()
