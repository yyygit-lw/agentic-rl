"""Measured process intervals only. Never infer charges from GPU time."""
from datetime import datetime,timedelta
from pathlib import Path
from .rl_eval import BASE,DEST,get
from .rl_metrics import csvout
from .rl_core import fingerprint,replace

def main():
    ledger=[]
    def add(label,a,b,seconds=None,source=""):
        if seconds is None and a and b:
            seconds=(datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
        if seconds and b and not a:
            a=(datetime.fromisoformat(b)-timedelta(seconds=seconds)).isoformat(timespec="seconds")
            source+="。开始时间由时长倒推"
        ledger.append(dict(job=label,instance="A100-SXM4-40GB x1",process_start=a,process_end=b,
            measured_s=seconds,source=source,instance_start="",instance_stop="",billed_h="",price_cny_per_h="",
            storage_cny="",other_cny="",debited_cny="",cumulative_cny="",remaining_cny="",status="未接入账单"))
    add("环境及权重下载",None,None,source="env/phase0.json，未记录完整时段")
    for name in ["base-pilot-v1b","base-cost-probe","real80-v1","roll40-v1","vp1-cal100","vp1-cal768","vp1-full-v1"]:
        path=Path("runs")/name/"runtime.json"
        d=get(path)
        add(name,d.get("start"),d["end"],d.get("total_s",d.get("total_seconds")),str(path)+("，仅覆盖续跑" if name=="vp1-full-v1" else ""))
    for name in ["pilot","B","A"]:
        p=BASE/name
        add(name,get(p/"parameters.json")["start"],get(p/"last.json")["at"],source="parameters.json → last.json，含验证和保存")
    for p in sorted(DEST.glob("*-*.json")):
        info=get(p)["info"]
        add(p.stem,info["begin"],info["end"],info["seconds"],str(p))
    for mode in ["free","preview","forced"]:
        p=BASE/"early"/(mode+".json")
        info=get(p)
        add("B25-"+mode,info["begin"],info["end"],source=str(p))
    extra=get(BASE/"pixels416.json")
    add("B416",extra["begin"],extra["end"],source="pixels416.json")
    add("准备数据、预热、等待、复核、备份等",None,None,source="无完整计费日志")
    csvout(Path("runs/cost.csv"),ledger)
    parts={name:sum(r["measured_s"] or 0 for r in ledger if f(r["job"]))/3600 for name,f in {
        "training":lambda k:k in ("A","B"),"pilot":lambda k:k=="pilot",
        "main_eval":lambda k:"-test-" in k or "-ood-" in k,
        "early":lambda k:k.startswith("B25-"),"pixels":lambda k:k=="B416"}.items()}
    print(parts)
    replace(Path("reports/process_hours.json"),parts)
    paths=[p for p in Path("zoomrl").glob("*.py")]+[p for p in Path("scripts").glob("*") if p.is_file()]
    for name in ("pilot","A","B"):
        root=BASE/name
        paths+=list(root.glob("s*/adapter_model.safetensors"))+[root/"last.json",root/"config.json",root/get(root/"last.json")["optimizer"]]
    paths+=list(DEST.glob("*.json"))+[BASE/"early"/"lock.json",Path("reports/results.csv"),Path("reports/replay.html")]
    Path("reports/checksums.txt").write_text("".join(f"{fingerprint(p)}  {p}\n" for p in sorted(paths)))

if __name__=="__main__": main()
