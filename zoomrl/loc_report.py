"""Paired, chart-clustered evaluation of frozen localizer arms. No test data or GPU."""
import argparse
import json
import os
import statistics
import tarfile
from pathlib import Path

from . import mix_policy as mp
from .loc_data import RUN, DATA, dataset
from .loc_reward import ARMS, measure
from .loc_train import STEPS, settings, first_check
from .sft_base_report import cluster_pair
from .rl_metrics import csvout

DEST = Path("reports/loc_v1")
PAIRS = [("C","A"),("B","A"),("C","B"),("C","sft"),("B","sft"),("A","sft"),("grpo","sft")]
LABELS = {"sft":"SFT 起点","grpo":"V2 原题 RL（历史）","A":"A 仅答案与费用",
          "B":"B 加覆盖","C":"C 加覆盖和中心"}
PANELS = {"year":"年份排名","inner":"中间年份","outer":"首尾年份",
          "dev":"混合验证","native_dev":"原题验证","rest":"其余混合题"}


def paths(name):
    if name in ARMS:
        path = RUN/name
        tag = mp.file_sha(path/"protocol.json")
        assert mp.load(path/"protocol.json")["config"] == dict(**settings(), arm=name)
        end = mp.load(path/"complete.json")
        assert end["protocol"]==tag and end["step"]==STEPS
        assert end["hash"]==mp.file_sha(path/end["adapter"]/"adapter_model.safetensors")
        f = RUN/"eval"/name
        assert mp.load(f/"protocol.json")["config"] == dict(arm=name,weights=end["hash"],plan=tag,
              batch=mp.EVAL_BATCH,budget=mp.LIMIT,greedy=True)
        return f,end["hash"]
    return mp.EVAL/name,mp.checkpoint(name)[1]


def read_panels(names, resolver=paths):
    geo=mp.load(DATA/"dev_geo.json")
    panels={}
    for panel in mp.PANELS:
        items=mp.tasks(panel)
        by_question=[dict(q=t,geo=geo.get(t["sample_id"])) for t in items]
        for name in names:
            loc,digest=resolver(name)
            final=mp.load(loc/"complete.json")
            assert final["weights"]==digest
            doc=mp.load(loc/(panel+".json"))
            assert doc["protocol"]==final["protocol"]==mp.file_sha(loc/"protocol.json")
            assert doc["stats"]==mp.detail(items,doc["rows"])==final["scores"][panel]
            for e,r in zip(by_question,doc["rows"],strict=True):
                t=e["q"]
                assert r["correct"]==(r["reason"]=="answer" and
                       mp.canonical(r["pred"],t["group"])==mp.canonical(t["answer"],t["group"]))
                loc_info=measure(e["geo"],r) if e["geo"] else {}
                e[name]=dict(**r,**loc_info)
        panels[panel]=by_question
    panels["year"]=[e for e in panels["dev"] if e["geo"]]
    panels["inner"]=[e for e in panels["year"] if not e["geo"]["edge"]]
    panels["outer"]=[e for e in panels["year"] if e["geo"]["edge"]]
    panels["rest"]=[e for e in panels["dev"] if not e["geo"]]
    assert [len(panels[p]) for p in PANELS]==[273,149,124,1252,467,979]
    return panels


def tabulate(names,panels,comparisons=PAIRS):
    summary={}
    paired=[]
    for key,entries in panels.items():
        loc=bool(entries[0]["geo"])
        for name in names:
            rows=[e[name] for e in entries]
            d=mp.report(rows)
            if loc:
                d.update(hit=sum(r["hit"] for r in rows),full=sum(r["full"] for r in rows),
                         mean_area=statistics.mean(r["area"] for r in rows),
                         center_median_px=statistics.median([r["offset"] for r in rows
                                            if r["offset"] is not None] or [0]))
            summary[key,name]=dict(panel=key,model=name,accuracy=d["ok"]/len(rows),**d)
        for metric in (("correct","hit") if loc else ("correct",)):
            points=[dict(q=e["q"],**{m:dict(correct=e[m][metric]) for m in names}) for e in entries]
            for new,old in comparisons:
                if new in names and old in names:
                    paired.append(dict(panel=key,metric=metric,**cluster_pair(points,new,old)))
    return summary,paired


def tables(names,summary,paired):
    lines=["| 末步模型 | 年份答对 / 273 | 精准定位 / 273 | 完整覆盖 / 273 | 中间年份答对 / 149 | 混合准确率 | 原题准确率 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for m in names:
        y=summary["year",m]
        lines.append(f'| {LABELS[m]} | {y["ok"]} | {y["hit"]} | {y["full"]} | {summary["inner",m]["ok"]} | '
                     f'{summary["dev",m]["accuracy"]:.2%} | {summary["native_dev",m]["accuracy"]:.2%} |')
    if not any(p["new"] in ARMS for p in paired):
        return lines
    lines+=["","| 同题比较 | 指标 | 改善 / 退步 | 变化（百分点）| 按图配对 95% 区间 |",
            "|---|---|---:|---:|---:|"]
    for p in paired:
        if p["new"] not in ARMS or p["panel"] not in ("year","native_dev","dev"):continue
        if p["old"]=="sft" and p["panel"]!="year":continue
        desc=PANELS[p["panel"]]+("定位" if p["metric"]=="hit" else "答题")
        lines.append(f'| {p["new"]} 相对 {p["old"]} | {desc} | {p["win"]} / {p["loss"]} | '
                     f'{p["pp"]:+.2f} | [{p["lo"]:+.2f}, {p["hi"]:+.2f}] |')
    return lines


def summarize(reference=False):
    items=dataset()
    cfg=settings()
    names=["sft","grpo"]
    train=[]
    if not reference:
        assert mp.load(RUN/"protocol.json")["config"]==cfg
        assert mp.load(RUN/"queue.json")["stage"]=="complete"
        for arm in ARMS:
            end=mp.load(RUN/arm/"complete.json")
            first_check(arm,mp.load(RUN/arm/"batch-0001.json")["rows"])
            train.append(dict(arm=arm,draws=end["draws"],updates=end["updates"],sha=end["hash"],
                              completed=end["verified"],total_loc_bonus=end["bonus"]))
        names+=list(ARMS)
    panels=read_panels(names)
    summary,paired=tabulate(names,panels)
    dest=DEST if reference else RUN/"summary"
    dest.mkdir(parents=True,exist_ok=True)
    prefix="reference_" if reference else ""
    csvout(dest/(prefix+"scores.csv"),list(summary.values()))
    csvout(dest/(prefix+"paired.csv"),paired)
    if train: csvout(dest/"training.csv",train)
    lines=["# 定位奖励对照实验"+(" · 训练前参照" if reference else ""),"",
           "主比较为同一批训练题、同一 SFT 起点下 C 相对 A 的年份答题和定位变化。历史 V2 原题 RL 的题目与步数不同，只作背景参照。",""]
    lines+=tables(names,summary,paired)
    lines+=["","精准定位要求第一次裁剪完整包含目标年份文字框，且框中心沿类别轴唯一最接近该年份。未调用和距离并列计为未命中。统计区间按原图配对重采样 5,000 次，反映验证图的抽样波动。三个训练组共用一个种子，本次不使用保留测试题。"]
    (dest/(prefix+"results.md")).write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:11]))

def archive():
    files=[RUN/"protocol.json",RUN/"queue.json",RUN/"console.log"]
    for arm in ARMS:
        path=RUN/arm
        end=mp.load(path/"complete.json")
        files.extend(path/k for k in ("protocol.json","last.json","complete.json","progress.json",end["optimizer"]))
        files.extend((path/end["adapter"]).glob("*"))
        files.extend(path.glob("batch-*.json"))
        files.extend((RUN/"eval"/arm).glob("*.json"))
    files.extend((RUN/"summary").glob("*"))
    tmp=RUN/"results.tar.part"
    with tarfile.open(tmp,"w") as tf:
        for f in sorted(files):
            assert f.is_file() and not f.is_symlink()
            tf.add(f,arcname=f.relative_to(RUN.parent))
    dst=RUN/"results.tar"
    tmp.replace(dst)
    mp.replace(RUN/"archive.json",dict(files=len(files),sha256=mp.file_sha(dst),at=mp.real.now()))
    print("ARCHIVE",mp.load(RUN/"archive.json"))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("reference","results","pack"))
    mode=p.parse_args().mode
    summarize(mode=="reference")
    if mode=="pack":archive()
