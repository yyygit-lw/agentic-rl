"""Vector figures for the paired reward experiment. Dots always represent training seeds."""
import csv,json,statistics
from pathlib import Path
from .rl2 import BASE,ARMS,SEEDS,PLAN,get,fingerprint,path
from .rl2_eval import LOCK
from .rl_metrics import csvout
OUT=Path("reports/rl2")
COL={"A":"#3166a0","B":"#ae432e","L":"#9a6a0f","F":"#07765e"}
TITLE={"A":"A　不扣调用费","B":"B　扣 0.10","L":"L　扣 0.02","F":"F　全错免调用费"}

def header(title,w=920,h=400):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {w} {h}" font-family="system-ui,sans-serif" fill="#1b3636" font-size="14"><title>{title}</title>',
            f'<rect width="{w}" height="{h}" rx="15" fill="#f7f9f6"/><text x="24" y="33" font-weight="650" font-size="20">{title}</text>']

def comparison(data):
    out=header("第 50 批验证结果　·　每行是同一方法的三个采样种子",940,445)
    for x,key,label,high in ((210,"accuracy","正确率",.25),(577,"call_rate","调用率",1.0)):
        out.append(f'<text x="{x}" y="72" font-weight="bold">{label}</text>')
        scale=lambda r: x+249*r/high
        for i in range(6):
            v=high*i/5
            u=scale(v)
            out.append(f'<path d="M{u} 115V385" stroke="#d4dfda"/><text x="{u}" y="103" font-size="12" text-anchor="middle">{100*v:.0f}%</text>')
        for i,arm in enumerate(ARMS):
            vals=[r[key] for r in data if r["split"]=="validation" and r["arm"]==arm]
            assert len(vals)==3
            avg=statistics.mean(vals)
            y=145+69*i
            c=COL[arm]
            if x==210:out.append(f'<text x="24" y="{y+5}" fill="{c}" font-weight="bold">{TITLE[arm]}</text>')
            out.append(f'<rect x="{x}" y="{y-13}" width="{scale(avg)-x}" height="26" fill="{c}" opacity=".17" rx="3"/>')
            out.append(f'<text x="{x+271}" y="{y+5}" fill="{c}" font-weight="bold">{100*avg:.1f}%</text>')
            for j,v in enumerate(vals):
                out.append(f'<circle cx="{scale(v)}" cy="{y+(j-1)*10}" r="4.4" fill="{c}"><title>{SEEDS[j]} · {100*v:.2f}%</title></circle>')
    out.append('<text x="24" y="420" fill="#4b635b" font-size="13">浅色条为均值，圆点从上到下依次是 70000、170000、270000。两列横轴范围不同，每个种子评测同样 150 题。</text></svg>')
    (OUT/"seeds.svg").write_text("".join(out))

def allocation(data):
    rows=[r for r in data if r["arm"] in ("L","F") and r["split"]=="test"]
    out=header("内部测试　·　只比较调用题目选择，相对等次数随机分配",940,492)
    top=max([abs(r[k]) for r in rows if "trigger_pp" in r for k in ("trigger_lo","trigger_hi")]+[1])
    limit=int(top)+1
    coord=lambda v: 540+v*226/limit
    for v in [-limit,-limit/2,0,limit/2,limit]:
        x=coord(v)
        col="#355351" if v==0 else "#d7ded9"
        out.append(f'<path d="M{x} 85V414" stroke="{col}"/><text x="{x}" y="73" text-anchor="middle">{v:+g}</text>')
    out.append('<text x="26" y="73">组别　种子　　　　调用次数</text><text x="802" y="73">净增百分点</text>')
    rows.sort(key=lambda r:(r["arm"]!="L",r["seed"]))
    for i,r in enumerate(rows):
        y=112+53*i
        c=COL[r["arm"]]
        out.append(f'<text x="28" y="{y+5}" fill="{c}" font-weight="bold">{r["arm"]}　　 {r["seed"]}</text><text x="208" y="{y+5}">{r["calls"]}</text>')
        if "trigger_pp" not in r:
            out.append(f'<text x="318" y="{y+5}">无可比较的触发选择</text>')
            continue
        lo,mid,hi=[r[k] for k in ("trigger_lo","trigger_pp","trigger_hi")]
        out.append(f'<path d="M{coord(lo)} {y}H{coord(hi)}" stroke="{c}" stroke-width="3" stroke-linecap="round"/><circle cx="{coord(mid)}" cy="{y}" r="6" fill="{c}"/><text x="805" y="{y+5}" fill="{c}">{mid:+.2f}</text>')
    out.append('<text x="26" y="449" font-size="13">两边都用同一套强制画框和禁用工具的缓存。点在零线右侧代表模型选题更好。</text><text x="26" y="473" font-size="13">线段为场景配对重抽 3,000 次的 95% 区间，不表示跨训练种子的波动。</text></svg>')
    (OUT/"allocation.svg").write_text("".join(out))

def index():
    info=get(OUT/"summary.json")
    comparison(info["tables"])
    allocation(info["tables"])
    with (OUT/"dev.csv").open(encoding="utf-8-sig") as f:
        dev=list(csv.DictReader(f))
    cost=Path("runs/cost.csv")
    with cost.open(encoding="utf-8-sig") as f:
        previous=[r for r in csv.DictReader(f) if not r["job"].startswith("rl2/")]
    additions=[]
    for group in [d for d in dev if d["step"]=="50" and d["reused"]=="False"]+info["tables"]:
        name=group.get("split","train")+"/"+group["arm"]+"-"+str(group["seed"])
        additions.append(dict(job="rl2/"+name,instance="A100-SXM4-40GB x1",process_start=group.get("start",group.get("begin")),
            process_end=group["end"],measured_s=group["wall_s"],source="reports/rl2/"+("results.csv" if "split" in group else "dev.csv"),status="未接入账单"))
    assert len(additions)==28
    csvout(cost,previous+additions)
    paths=[PLAN,LOCK,*Path("zoomrl").glob("rl2*.py"),*Path("scripts").glob("rl2*"),Path("tests/test_rl2.py")]
    ledger=[]
    for seed in SEEDS:
        for arm in ARMS:
            p=path(arm,seed)
            meta=get(p/"s050/step.json")
            fp=p/"s050/adapter_model.safetensors"
            assert fingerprint(fp)==meta["hash"]
            paths.extend([fp,p/"s050/adapter_config.json",p/"s050/step.json"])
            ledger.append(dict(arm=arm,seed=seed,adapter=str(fp),sha256=meta["hash"],
               start=get(p/"parameters.json")["start"],end=meta["at"],reused=seed==70000 and arm in "AB"))
    csvout(OUT/"models.csv",ledger)
    paths.extend(sorted((BASE/"paired").glob("*-*.json")))
    paths.extend(sorted(OUT.glob("*.csv")))
    paths.extend(sorted(OUT.glob("*.svg")))
    (OUT/"checksums.txt").write_text("".join(f"{fingerprint(p)}  {p}\n" for p in sorted(paths)))
if __name__=="__main__":index()
