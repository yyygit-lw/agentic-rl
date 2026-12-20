"""Erratum to the locked B25 analysis entry point. Use branch names instead of list order."""
from .rl_early import D,CONDITIONS,check,DEST,data,get,replace,audit,randomize,paired,stats,csvout

def simulate(by_mode):
    return randomize(free=by_mode["free"],forced=by_mode["forced"],direct=by_mode["preview"])

def main():
    spec=get(D/"lock.json")
    assert check()==spec["spec"] and spec["at"]<get(DEST/"freeze.json")["at"]
    groups={}
    for mode in CONDITIONS:
        rows=get(D/(mode+".json"))["rows"]
        assert len(rows)==300
        for t,r in zip(data()["test"],rows):
            assert r["mode"]==mode
            audit(t,r)
        groups[mode]=rows
    rd,seeds=simulate(groups)
    table=[dict(condition="B25."+mode,**stats(groups[mode])) for mode in CONDITIONS]
    table.append(dict(condition="B25.random",**rd["mean"]))
    csvout(D/"seeds.csv",seeds)
    csvout(D/"results.csv",table)
    delta=paired([r["correct"] for r in groups["free"]],[r["correct"] for r in groups["preview"]])
    replace(D/"metrics.json",dict(table=table,random=rd,vs_direct=delta))
    print([(r["condition"],r["ok"],r["calls"]) for r in table],rd["delta"])
if __name__=="__main__":main()
