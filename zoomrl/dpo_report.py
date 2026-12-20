"""CPU-only replay, fit checks and paired validation for the frozen zoom DPO run."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .dpo_train import BATCH,BETA,DATA,END,EVAL,N,RUN,SFT_SHA,config,eval_config,mp,samples
from .loc_report import LABELS,paths,read_panels,tabulate
from .loc_diagnostics import check_eval,flips,outcomes
from .loc_view import make_page
from .rl_metrics import csvout

DEST=Path("reports/zoom_dpo_v1")
MODELS=["sft","DPO","A","B","C","grpo"]
NAMES={**LABELS,"DPO":"动作级 DPO"}
PAIRS=[("DPO",m) for m in MODELS if m!="DPO"]


def softplus(x):
    return max(x,0.)+math.log1p(math.exp(-abs(x)))


def train_stats():
    tag=mp.file_sha(RUN/"protocol.json")
    assert mp.load(RUN/"protocol.json")["config"]==config()
    _,meta=mp.restore(RUN,tag)
    end=mp.load(RUN/"complete.json")
    assert all(end[k]==v for k,v in meta.items()) and end["hash"]!=SFT_SHA
    assert end["step"]==END and end["seen"]==N
    ids=[t["sample_id"] for t,_ in samples()]
    log=[mp.load(RUN/f"batch-{i:04d}.json") for i in range(1,END+1)]
    assert [k for row in log for k in row["ids"]]==ids
    for i,row in enumerate(log,1):
        assert row["step"]==i and row["tag"]==tag and math.isfinite(row["grad"]) and row["grad"]>0
        assert len(row["margin"])==len(row["ids"])==min(BATCH,N-(i-1)*BATCH)
        assert math.isclose(row["loss"],mean(softplus(-BETA*x) for x in row["margin"]),abs_tol=1e-6)
    assert max(map(abs,log[0]["margin"]))<.002
    stats=[]
    for name,weight,key in (("reference",SFT_SHA,"ref_sha"),("fit",end["hash"],"fit_sha")):
        file=RUN/(name+".json")
        assert mp.file_sha(file)==end[key]
        doc=mp.load(file)
        assert doc["tag"]==tag and doc["weights"]==weight and doc["ids"]==ids
        assert all(len(pair)==2 and all(math.isfinite(v) and v<=0 for v in pair) for pair in doc["values"])
        stats.append(doc["values"])
    pairs=mp.load(DATA/"pairs.json")
    details=[]
    for e,ref,fit in zip(pairs,*stats,strict=True):
        delta=(fit[0]-ref[0])-(fit[1]-ref[1])
        details.append(dict(id=e["id"],ref_chosen=ref[0],ref_rejected=ref[1],
            final_chosen=fit[0],final_rejected=fit[1],relative_change=delta,
            source_chosen=e["chosen"]["arm"],source_rejected=e["rejected"]["arm"],
            chosen_box=e["chosen"]["args"]["bbox_2d"],rejected_box=e["rejected"]["args"]["bbox_2d"],
            chosen_spacing=e["chosen"]["distance"],rejected_spacing=e["rejected"]["distance"],
            equal_length=len(e["chosen"]["tokens"])==len(e["rejected"]["tokens"])))
    result=dict(n=N,steps=END,beta=BETA,sha=end["hash"],max_mib=max(z["peak_mib"] for z in log),
        initial_loss=math.log(2),final_loss=mean(softplus(-BETA*r["relative_change"]) for r in details),
        improved=sum(r["relative_change"]>0 for r in details),
        preferred_before=sum(a>b for a,b in stats[0]),preferred_after=sum(a>b for a,b in stats[1]),
        chosen_increased=sum(r["final_chosen"]>r["ref_chosen"] for r in details),
        avg_chosen_delta=mean(r["final_chosen"]-r["ref_chosen"] for r in details),
        avg_rejected_delta=mean(r["final_rejected"]-r["ref_rejected"] for r in details))
    assert abs(result["final_loss"]-end["training_loss"])<1e-6 and result["improved"]==end["improved"]
    DEST.mkdir(parents=True,exist_ok=True)
    csvout(DEST/"training_pairs.csv",details)
    mp.replace(DEST/"fit.json",result)
    print("TRAIN",result,flush=True)
    return end


def panel_data(end):
    def resolver(name):
        if name!="DPO":
            return paths(name)
        assert mp.load(EVAL/"protocol.json")["config"]==eval_config(end)
        return EVAL,end["hash"]
    return read_panels(MODELS,resolver=resolver)


def compare(panels):
    summary,paired=tabulate(MODELS,panels,comparisons=PAIRS)
    csvout(DEST/"scores.csv",list(summary.values()))
    csvout(DEST/"paired.csv",paired)
    splits=["year","inner","outer"]
    csvout(DEST/"localization.csv",[outcomes(panels[p],m,p) for p in splits for m in MODELS])
    csvout(DEST/"flips.csv",[row for p in splits for new,old in PAIRS for row in flips(panels[p],new,old,p)])
    cases=[]
    for e in panels["year"]:
        item=dict(id=e["q"]["sample_id"],question=e["q"]["question"],gt=e["q"]["answer"],edge=e["geo"]["edge"])
        for name in ["sft","DPO"]:
            r=e[name]
            item.update({f"{name}_{k}":r[k] for k in ["correct","pred","hit","full","offset"]})
            item[name+"_first_box"]=r["calls"][0]["rect"] if r["calls"] else None
        cases.append(item)
    csvout(DEST/"cases.csv",cases)
    lines=["# 动作级 DPO 验证结果","",
        "同一份 SFT 适配器是训练起点和固定参考。主比较为 DPO 与 SFT 在 273 张验证图上的答题和首次精准定位。其余模型用于参考。","",
        "| 模型 | 年份答对 / 273 | 精准定位 / 273 | 完整覆盖 / 273 | 中间年份答对 / 149 | 混合验证 / 1,252 | 原题验证 / 467 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        y=summary["year",m]
        lines.append(f'| {NAMES[m]} | {y["ok"]} | {y["hit"]} | {y["full"]} | {summary["inner",m]["ok"]} | '
                     f'{summary["dev",m]["accuracy"]:.2%} | {summary["native_dev",m]["accuracy"]:.2%} |')
    lines+=["","| DPO 相对 SFT | 改善 | 退步 | 变化（百分点） | 按图配对 95% 区间 |",
               "|---|---:|---:|---:|---:|"]
    panels_cn=dict(year="全部年份",inner="中间年份",outer="首尾年份",native_dev="原题验证",dev="混合验证",rest="其他混合题")
    for key in panels_cn:
        for r in paired:
            if r["old"]!="sft" or r["panel"]!=key:
                continue
            label=panels_cn[key]+("定位" if r["metric"]=="hit" else "答题")
            lines.append(f'| {label} | {r["win"]} | {r["loss"]} | {r["pp"]:+.2f} | [{r["lo"]:+.2f}, {r["hi"]:+.2f}] |')
    lines+=["","按原图配对重采样 5,000 次，区间只反映验证图片的抽样波动。训练只有一个种子，未评测保留测试题。"
            "精准定位要求首框完整包含目标文字，且沿类别轴的中心唯一最接近该标签。未调用和并列按未命中计算。"]
    (DEST/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","results","all"))
    args=p.parse_args()
    end=train_stats()
    if args.mode!="train":
        panels=panel_data(end)
        compare(panels)
        if args.mode=="all":
            check_eval(panels,["DPO"])
            make_page(DEST/"cases.html",MODELS,entries=panels["year"],labels=NAMES)
