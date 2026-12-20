"""ChartQA v2 teachers. Evidence is used to build demonstrations, never as prompt text."""
from itertools import combinations
import csv, io, math, re
from decimal import Decimal
from random import Random
from PIL import ImageColor
from .sft_points import key, clean, view, points, rect_xy, nearby
from .sft_build import tasks_for, bar_count
from .mix_index import SEED
from . import real

PALETTE = {"#2876dd":"blue", "#0f283e":"navy", "#bababa":"gray", "#87bc24":"green",
           "#a60b0b":"red", "#5d2b76":"purple", "#ebb523":"gold"}
RANK = ("highest","lowest","second highest","second lowest")

def short(s):
    return bool(re.fullmatch(r"[A-Za-z]{2,22}|(?:19|20)\d\d",s) and
                key(s) not in ("na","unknown","none","no","yes","etc"))

def safe_label(s):
    return 0<len(s)<=52 and not any(c in s for c in ['"',"<",">","|","…","...","*","\n","\\","�"])

def value(s):
    s=clean(s).removesuffix("%").strip()
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:[ ,]\d{3})+)(?:\.\d+)?",s):return None
    return Decimal(s.replace(",","").replace(" ",""))

def xy(b):
    return [math.floor(b["x"]),math.floor(b["y"]),math.ceil(b["x"]+b["w"]),math.ceil(b["y"]+b["h"])]

def valid(im,r):
    x,y,X,Y=r
    return 0<=x<X<=im.width and 0<=y<Y<=im.height

def ink(im,r):
    if not valid(im,r):return False
    h=im.crop(r).convert("L").histogram()
    return sum(h[:175])>=9 and sum(h[207:])>=10

def region(im,r,w=186,h=112):
    x,y,X,Y=r
    assert valid(im,r)
    W,H=im.size
    w,h=min(W,max(w,X-x+32)),min(H,max(h,Y-y+30))
    a,b=max(0,min(W-w,(X+x-w)//2)),max(0,min(H-h,(Y+y-h)//2))
    return [1000*a//W,1000*b//H,math.ceil(1000*(a+w)/W),math.ceil(1000*(b+h)/H)]

def ranked(values,sizes,rank):
    """Match the rank in the table to a visible, unambiguous bar length."""
    sign=-1 if rank in ("highest","second highest") else 1
    order=sorted(range(len(values)),key=lambda j:sign*values[j])
    if len(values)<2 or (rank.startswith("second") and len(values)<4):return None
    k=int(rank.startswith("second"))
    i=order[k]
    for r,j in enumerate(order):
        if j==i:continue
        if values[j]==values[i] or (1 if r>k else -1)*sign*(sizes[j]-sizes[i])<4:return None
    if k and values[order[0]]==values[i]:return None
    return i

def episode(op,q,a,regions=(),group=None,pair=None,**support):
    a=str(a)
    if not re.fullmatch("[A-Za-z]+|[0-9]+",a):raise ValueError("not short")
    return dict(op=op,question=q,answer=a,group=group or ("digits" if a.isdecimal() else "word"),
                boxes=[b for b,_ in regions],targets=[r for _,r in regions],pair=pair,support=support)

def parse_table(raw):
    data=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    if len(data)<2 or not data[0]:return None
    cols=list(map(key,data[0][1:]))
    if len(set(cols))!=len(cols):return None
    out={}
    for row in data[1:]:
        if len(row)!=len(cols)+1 or not row[0].strip() or key(row[0]) in out:return None
        out[key(row[0])]=dict(zip(cols,map(value,row[1:])))
    return cols,out

def bars(im,d,table):
    """Check the entire ranking, including categories lacking an integer data label."""
    cols,rows=table
    if len(cols)!=1 or len(d["models"])!=1:return None
    m=d["models"][0]
    labels=d["general_figure_info"]["x_axis"]["major_labels"]
    n=len(m["x"])
    if not 3<=n<=32 or n!=len(rows) or any(len(v)!=n for v in
        (m["y"],m["bboxes"],m["colors"],labels["values"],labels["bboxes"])):return None
    names=list(map(key,m["x"]))
    if set(names)!=set(rows) or names!=list(map(key,labels["values"])):return None
    if len({clean(s).endswith("%") for s in m["y"]})!=1:return None
    v=d["type"]=="v_bar"
    nums=[];sizes=[];anchors=[];baseline=[]
    for i,name in enumerate(names):
        num=value(m["y"][i])
        if num is None or num!=rows[name][cols[0]]:return None
        b=m["bboxes"][i]
        r=xy(b)
        anchor=xy(labels["bboxes"][i])
        if not valid(im,r) or min(b["w"],b["h"])<3:return None
        x,y,X,Y=r
        if (abs((anchor[0]+anchor[2]-x-X)/2)>7 if v else abs((anchor[1]+anchor[3]-y-Y)/2)>7):return None
        if (anchor[1]<Y-2 if v else anchor[2]>x+2):return None
        expected=ImageColor.getrgb(m["colors"][i])
        actual=im.getpixel(((x+X)//2,(y+Y)//2))
        if max(abs(k-j) for k,j in zip(expected,actual))>22:return None
        baseline.append(Y if v else x)
        nums.append(num);sizes.append(b["h"] if v else b["w"])
        anchors.append(anchor)
    if max(baseline)-min(baseline)>2:return None
    return nums,sizes,anchors

def single(name,im,d,raw,table,qa,rng):
    ps=points(im,d,raw)
    by={p["index"]:p for p in ps}
    result=[]
    m=d["models"][0]
    verified=bars(im,d,table)
    pairs=[]
    if verified:
        vals,sizes,anchors=verified
        for rank in RANK:
            i=ranked(vals,sizes,rank)
            if i is None:continue
            label=clean(m["x"][i])
            if not short(label) or not ink(im,anchors[i]):continue
            pairs.append((rank,i,label))
        rng.shuffle(pairs)
        # Favor name/value pairs over year/value pairs. A rank must have a unique visual winner.
        pairs.sort(key=lambda x:(x[1] not in by,x[2].isdigit()))
        if pairs:
            rank,i,label=pairs[0]
            region_label=region(im,anchors[i],206,118)
            desc="year" if label.isdigit() else "category"
            q=rng.choice([f"Which {desc} has the {rank} value?",f"Which {desc} ranks {rank} by value on this chart?",
                          f"Give the {desc} associated with the {rank} figure."])
            evidence=dict(rank=rank,index=i,label=label,number=str(vals[i]))
            tag=name+"/rank" if i in by else None
            result.append(episode("rank_label",q,label,[(region_label,anchors[i])],pair=tag,**evidence))
            if i in by:
                p=by[i]
                q=rng.choice([f"What is the {rank} value in this chart?",f"Report the {rank} number shown on the bars."])
                if p["percent"]:q+=" Omit the percent sign."
                result.append(episode("rank_value",q,p["value"],[(view(im,p),p["ink"])],pair=tag,**evidence))
            # Include a second ranked word from charts with multiple clear labels.
            extra=next(((r,j,s) for r,j,s in pairs[1:] if s.isalpha() and j!=i),None)
            if extra and not label.isalpha():
                r,j,s=extra
                result.append(episode("rank_label",f"Which category has the {r} value?",s,
                    [(region(im,anchors[j]),anchors[j])],rank=r,index=j,label=s,number=str(vals[j])))
        names=[clean(x) for x in m["x"]]
        words=[i for i,s in enumerate(names) if short(s) and s.isalpha() and ink(im,anchors[i])]
        # Large, separated bars can be compared without a tool. Randomize both order and direction.
        choices=[(i,j) for i,j in combinations(words,2) if abs(sizes[i]-sizes[j])>=.16*max(im.size)
                 and (sizes[i]-sizes[j])*(vals[i]-vals[j])>0 and
                 abs(i-j)>=max(1,len(vals)//4) and len(vals)<=12]
        if choices:
            i,j=rng.sample(rng.choice(choices),2)
            direction=rng.choice(["higher","lower"])
            k=(max if direction=="higher" else min)((i,j),key=lambda a:vals[a])
            q=f'Which has a {direction} value, "{names[i]}" or "{names[j]}"?'
            result.append(episode("compare",q,names[k],indices=[i,j],values=[str(vals[i]),str(vals[j])],
                                  labels=[names[i],names[j]],direction=direction))
        labels=[i for i in words if i in by and vals.count(vals[i])==1 and
                not any(t["op"]=="rank_label" and t["answer"]==names[i] for t in result)]
        if labels:
            i=rng.choice(labels)
            p=by[i]
            number=str(p["value"])+("%" if p["percent"] else "")
            q=f"Which category has a value of {number}?"
            result.append(episode("lookup",q,names[i],[(view(im,p),p["ink"]),(region(im,anchors[i]),anchors[i])],
                                  label=names[i],index=i,number=number))
        # A native name question must agree with both its original label and the ranking.
        for q in qa:
            hit=next(((r,i,s) for r,i,s in pairs if key(s)==key(q["answer"]) and s.isalpha() and
                r in ("highest","lowest") and re.search(r"\b(highest|largest|most|greatest|maximum|biggest)\b"
                if r=="highest" else r"\b(lowest|smallest|least|minimum|fewest)\b",q["question"],re.I)),None)
            if hit and not re.search(r"\b(second|third|difference|combined|except)\b",q["question"],re.I):
                rank,i,label=hit
                result.append(episode("native_label",q["question"],q["answer"],[(region(im,anchors[i]),anchors[i])],
                    group=q["group"],index=i,rank=rank,origin=q["origin"],row=q["row"]))
                break
    if len(ps)>=2:
        arith=[t for t in tasks_for(name,im,d,ps) if t["op"] in ("sum","difference")]
        # v1 required at least one distant pair per chart. Newly held-out charts often have only
        # two close, independently verified printed integers. Keep them for both operations.
        if not arith:
            options=[(a,b) for a,b in combinations(ps,2) if a["value"]!=b["value"] and
                     a["percent"]==b["percent"] and not real.coverage(a["ink"],b["ink"])]
            if options:
                p,q=rng.choice(options)
                merge=nearby(im,p,q)
                boxes=([merge] if merge and all(real.coverage(rect_xy(merge,im),u["ink"])==1 for u in (p,q))
                       else [view(im,p),view(im,q)])
                pair=f'"{p["label"]}" and "{q["label"]}"'
                total=p["value"]+q["value"];delta=abs(p["value"]-q["value"])
                addition=f"Add the printed values for {pair}."+(" Omit the percent sign." if p["percent"] else "")
                diff=(f"How many percentage points separate {pair}?" if p["percent"]
                      else f"Find the absolute difference between the printed values for {pair}.")
                for op,question,ans in [("sum",addition,total),("difference",diff,delta)]:
                    arith.append(dict(op=op,question=question,answer=str(ans),boxes=boxes,points=[p,q]))
        rng.shuffle(arith)
        for t in arith[:2]:
            pts=t["points"]
            regs=[(box,pts[j]["ink"]) for j,box in enumerate(t["boxes"])]
            result.append(episode(t["op"],t["question"],t["answer"],regs,operands=pts))
    if ps:
        # Native reads require an explicit category in the question and agreement with the printed value.
        options=[(q,p) for q in qa for p in ps if q["answer"]==str(p["value"]) and len(p["label"])>=3
                 and re.search(r"(?<!\w)"+re.escape(key(p["label"]))+r"(?!\w)",key(q["question"]))
                 and not re.search(r"\b(combined|sum|more than|fewer|average|difference|ratio|minus)\b",q["question"],re.I)]
        if options:
            q,p=options[0]
            result.append(episode("native_read",q["question"],q["answer"],[(view(im,p),p["ink"])],
                group=q["group"],index=p["index"],label=p["label"],origin=q["origin"],row=q["row"]))
        elif rng.random()<.30:
            p=rng.choice(ps)
            q=f'What value is printed for "{p["label"]}"?'+(" Omit the percent sign." if p["percent"] else "")
            result.append(episode("read",q,p["value"],[(view(im,p),p["ink"])],index=p["index"],label=p["label"]))
    count=bar_count(im,d)
    if count and rng.random()<.46:
        result.append(episode("count",rng.choice(["How many bars are visible?","Count the bars in the chart."]),
                              count,group="count"))
    return result

def legend(im,d,table):
    cols,_=table
    items=d["general_figure_info"].get("legend",{}).get("items",[])
    if not 2<=len(items)<=7 or len(items)!=len(cols) or len(items)!=len(d["models"]):return []
    models={key(m["name"]):m for m in d["models"]}
    if set(models)!=set(cols):return []
    entries=[]
    for item in items:
        label=clean(item["label"]["text"])
        if not safe_label(label) or key(label)!=key(item["model"]) or key(label) not in models:return []
        icon=xy(item["preview"]["bbox"])
        text=xy(item["label"]["bbox"])
        if not valid(im,icon) or not ink(im,text):return []
        x,y,X,Y=icon
        code="#%02x%02x%02x"%im.getpixel(((x+X)//2,(y+Y)//2))
        colors=models[key(label)]["colors"]
        if code not in PALETTE or (set(colors) if isinstance(colors,list) else {colors})!={code}:return []
        target=[min(x,text[0]),min(y,text[1]),max(X,text[2]),max(Y,text[3])]
        entries.append(dict(label=label,color=PALETTE[code],rect=target,code=code))
    if any(len({a[k] for a in entries})!=len(items) for k in ("label","color")):return []
    return entries

def compare_series(im,d,table,entries,rng):
    """Read a category in grouped or stacked bars, then trace its leading segment to the legend."""
    if d["type"] not in ("v_bar","h_bar"):return
    _,table_rows=table
    v=d["type"]=="v_bar"
    models={key(m["name"]):m for m in d["models"]}
    axis=d["general_figure_info"]["x_axis"]["major_labels"]
    categories=list(map(key,axis["values"]))
    if len(categories)!=len(set(categories)) or not 2<=len(categories)<=25:return
    indices=list(range(len(categories)))
    rng.shuffle(indices)
    for j in indices:
        cat=clean(axis["values"][j])
        if not safe_label(cat) or key(cat) not in table_rows:continue
        row=table_rows[key(cat)]
        sizes=[];nums=[];rects=[]
        for entry in entries:
            col=key(entry["label"]);m=models[col]
            if list(map(key,m["x"]))!=categories or len(m["bboxes"])!=len(categories):break
            n=value(m["y"][j]);b=m["bboxes"][j];r=xy(b)
            if n is None or n<=0 or n!=row[col] or not valid(im,r) or min(b["w"],b["h"])<5:break
            x,y,X,Y=r
            if im.getpixel(((x+X)//2,(y+Y)//2))!=ImageColor.getrgb(entry["code"]):break
            sizes.append(b["h"] if v else b["w"]);nums.append(n);rects.append(r)
        if len(nums)!=len(entries):continue
        if any(abs(a*max(nums)-b*max(sizes))>3*max(nums) for a,b in zip(sizes,nums)):continue
        area=[fn(r[k] for r in rects) for k,fn in enumerate((min,min,max,max))]
        anchor=xy(axis["bboxes"][j])
        if not ink(im,anchor):continue
        axis_dim=0 if v else 1
        if abs(sum(area[axis_dim::2])-sum(anchor[axis_dim::2]))>16:continue
        area=[fn(area[k],anchor[k]) for k,fn in enumerate((min,min,max,max))]
        for rank in rng.sample(["highest","lowest"],2):
            i=ranked(nums,sizes,rank)
            if i is None or not short(entries[i]["label"]):continue
            lab=entries[i]["label"];rect=entries[i]["rect"]
            return episode("series",f'For "{cat}", which series has the {rank} value? Give its legend label.',
                lab,[(region(im,area),area),(region(im,rect,260,108),rect)],
                category=cat,rank=rank,labels=[e["label"] for e in entries],values=list(map(str,nums)))
    return None

def multiple(name,im,d,table,rng):
    entries=legend(im,d,table)
    if not entries:return []
    # Always use the same crop for color and label. Its location should not encode the response type.
    target=rng.choice([e for e in entries if short(e["label"])] or entries)
    label,color,r=target["label"],target["color"],target["rect"]
    reg=[(region(im,r,270,116),r)]
    clarification=' Use "blue" for bright blue and "navy" for dark blue.'
    tag=name+"/legend" if short(label) else None
    tasks=[episode("color",f'What color marks "{label}" in the legend?'+clarification,color,reg,
                   group="color",pair=tag,**target)]
    if tag:
        color_text={"navy":"dark navy blue","blue":"bright blue"}.get(color,color)
        tasks.append(episode("legend",f"Which legend label corresponds to the {color_text} marker?",label,reg,
                             pair=tag,**target))
    if rng.random()<.58:
        tasks.append(episode("series_count","How many series are listed in the legend?",len(entries),group="count"))
    comparison=compare_series(im,d,table,entries,rng)
    if comparison:tasks.append(comparison)
    return tasks

def build_tasks(name,im,d,raw,qa):
    table=parse_table(raw)
    if not table:return []
    rng=Random(f"{SEED}/mixed/{name}")
    if name.startswith("two_col_") and d["type"] in ("v_bar","h_bar") and len(d["models"])==1:
        tasks=single(name,im,d,raw,table,qa,rng)
    elif name.startswith("multi_col_"):
        tasks=multiple(name,im,d,table,rng)
    else:return []
    out=[];seen=set()
    for t in tasks:
        if t["question"] in seen:continue
        seen.add(t["question"])
        assert len(t["targets"])==len(t["boxes"])<=2
        for b,target in zip(t["boxes"],t["targets"]):
            assert real.coverage(rect_xy(b,im),target)==1
        if t["op"] in ("sum","difference"):
            assert all(any(real.coverage(rect_xy(b,im),p["ink"])==1 for b in t["boxes"])
                       for p in t["support"]["operands"])
        out.append(dict(id=f"mix_{name}_{len(out)}",source=name,**t))
    return out
