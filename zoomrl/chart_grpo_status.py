"""Read-only status, timing and reward audit for the full paid-zoom job."""
from datetime import datetime,timedelta
import statistics
import json,copy
from .chart_grpo_full import (POLICY,END,ADAPTER,CLIP,BA,G,core,plan,load,priced,
                             policy_stats,file_sha)

def eta(progress,now):
    """Use completed work only. The timestamp is for training, excluding the two dev runs."""
    rate=progress["mean_step_s"]
    last=datetime.fromisoformat(progress["at"])
    end=last+timedelta(seconds=(END-progress["step"])*rate)
    return dict(mean_step_s=round(rate,2),hours_per_epoch=round(rate*END/3600,2),
                last_progress=last.isoformat(),age_s=round((now-last).total_seconds()),train_eta=end.isoformat(timespec="seconds"))

def status():
    protocol=POLICY/"protocol.json"
    assert load(protocol)["config"]==plan()
    tag=file_sha(protocol)
    progress=load(POLICY/"progress.json")
    step=progress["step"]
    assert progress["total"]==END and step<=END
    steps=[];stats=[]
    for i in range(1,step+1):
        doc=load(POLICY/f"batch-{i:04d}.json")
        assert doc["step"]==i and tag==doc["protocol"]
        rows=copy.deepcopy(doc["rows"])
        priced(rows)
        assert rows==doc["rows"] and doc["stats"]==policy_stats(rows)
        assert len(rows)==BA*G
        assert doc["grad"]["supervised_tokens"]==sum(r["length"] for r in rows if r["adv"])
        steps.append(doc)
        stats.append(doc["stats"])
    last=load(POLICY/"last.json")
    core.restore(last,tag)
    assert last["opt_hash"]==file_sha(POLICY/last["optimizer"])
    assert last["hash"]!=ADAPTER or not any(s["grad"]["updated"] for s in steps)
    now=datetime.now().astimezone()
    data=dict(server_time=now.isoformat(timespec="seconds"),step=step,total=END,questions=step*BA,
              trajectories=step*BA*G,optimizer_steps=sum(s["grad"]["updated"] for s in steps),
              checkpoint=last["step"],adapter=last["hash"],
              mean_sample_s=round(statistics.mean(s["sample_seconds"] for s in steps),2),
              mean_backward_and_checks_s=round(statistics.mean(s["seconds"]-s["sample_seconds"] for s in steps),2),
              recent_mean_s=round(statistics.mean(s["seconds"] for s in steps[-20:]),2),
              **eta(progress,now))
    data["sample_stats"]={k:sum(s[k] for s in stats) for k in
        ("ok","invalid","total","multi","active","mixed","fee_only")}
    data["mean_fee"]=round(statistics.mean(s["mean_calls"] for s in stats)*plan()["cost"],5)
    data["last_batch_seconds"]=[round(s["seconds"],2) for s in steps[-10:]]
    data["eval_complete"]=(POLICY/"results.json").is_file()
    return data

if __name__=="__main__":print(json.dumps(status(),ensure_ascii=False))
