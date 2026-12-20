"""Cross-check original annotations, tables, bar geometry and printed ink before using a label."""
import csv,io,itertools,math,re,unicodedata
from collections import Counter
from decimal import Decimal,InvalidOperation
from PIL import Image,ImageColor
import numpy as np
from . import real

def clean(s):
    s=unicodedata.normalize("NFKC",str(s)).strip()
    return " ".join(s.split())

def key(s):
    return clean(s).casefold().replace("–","-").replace("−","-").replace("’","'")

def numeric(s):
    s=clean(s).strip().removesuffix("%").strip()
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:[ ,]\d{3})+)(?:\.\d+)?",s):return None
    try:d=Decimal(s.replace(" ","").replace(",",""))
    except InvalidOperation:return None
    if d!=d.to_integral_value() or d<=0 or d>99999:return None
    return int(d)

def table_rows(raw):
    rows=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    seen={}
    for row in rows[1:]:
        if len(row)!=2 or not row[0].strip():continue
        k=key(row[0])
        seen[k]=None if k in seen else numeric(row[1])
    return seen

def bar_evidence(image,b,vertical,value,pct,color):
    """For a Statista-style plot the value is just above or to the right of a bar."""
    x,y,w,h=[round(b[k]) for k in ("x","y","w","h")]
    W,H=image.size
    if x<0 or y<0 or x+w>W or y+h>H or min(w,h)<6:return None
    center=image.getpixel((x+w//2,y+h//2))
    if max(abs(a-v) for a,v in zip(center,ImageColor.getrgb(color)))>22:return None
    digits=len(str(value))
    length=digits*7.6+(11 if pct else 0)+(3 if digits>3 else 0)
    if vertical:
        mid=x+w/2+2
        left,top,right,bottom=mid-length/2-5,y-24,mid+length/2+5,y-3
    else:
        mid=y+h/2+2
        left,top,right,bottom=x+w+3,mid-10,x+w+14+length,mid+10
    r=[round(t) for t in (left,top,right,bottom)]
    if r[0]<0 or r[1]<0 or r[2]>W or r[3]>H:return None
    arr=np.asarray(image.crop(r),dtype=np.int16)
    ink=(arr.max(2)<172)&((arr.max(2)-arr.min(2))<45)
    yy,xx=np.where(ink)
    if len(xx)<10*digits or max(yy)-min(yy)<5 or max(yy)-min(yy)>14:return None
    if max(xx)-min(xx)+1<max(3,round(length*.57)) or max(xx)-min(xx)+1>length+8:return None
    box=[r[0]+int(min(xx))-2,r[1]+int(min(yy))-2,r[0]+int(max(xx))+3,r[1]+int(max(yy))+3]
    if vertical and abs((box[0]+box[2])/2-mid)>6:return None
    if not vertical and abs((box[1]+box[3])/2-mid)>5:return None
    return box

def points(image,d,raw):
    if d.get("type") not in ("v_bar","h_bar") or len(d.get("models",[]))!=1:return []
    m=d["models"][0]
    vertical=d["type"]=="v_bar"
    labels=m["x"]
    boxes=m["bboxes"]
    values=m["y"]
    n=len(labels)
    if n<3 or n>40 or not (n==len(boxes)==len(values)==len(m["colors"])):return []
    axis=d.get("general_figure_info",{}).get("x_axis",{}).get("major_labels",{}).get("values",[])
    if list(map(key,axis))!=list(map(key,labels)):return []
    if len(set(map(key,labels)))!=n:return []
    table=table_rows(raw)
    direction="x" if vertical else "y"
    locations=[b[direction] for b in boxes]
    if any(b<=a for a,b in zip(locations,locations[1:])):return []
    usable=[]
    for i,(label,number,b,color) in enumerate(zip(labels,values,boxes,m["colors"])):
        label=clean(label)
        if not 1<=len(label)<=48 or any(s in label for s in ("<",">","...","…","�","|","{","}","*","\\",'"')):continue
        if not re.search(r"[a-zA-Z0-9]",label):continue
        v=numeric(number)
        if v is None or v!=table.get(key(label)):continue
        pct=clean(number).endswith("%")
        box=bar_evidence(image,b,vertical,v,pct,color)
        if box is None:continue
        usable.append(dict(index=i,label=label,value=v,percent=pct,ink=box,
            bar=[int(b[k]) for k in ("x","y","w","h")],vertical=vertical))
    return usable

def rect_xy(box,im):
    return real.rectangle("box",dict(bbox_2d=box),*im.size)

def view(im,target,scale=1):
    """Center around the printed number with a slice of its bar for spatial context."""
    W,H=im.size
    x,y,X,Y=target["ink"]
    v=target["vertical"]
    bar=target["bar"]
    if v:
        width=max(132,min(205,bar[2]*3),X-x+70)*scale
        height=max(154,min(242,bar[3]+84))*scale
        cx,cy=(x+X)/2,(y+Y)/2+height*.20
    else:
        width=max(175,min(263,bar[2]+130),X-x+100)*scale
        height=max(104,min(169,bar[3]*4))*scale
        cx,cy=(x+X)/2-width*.20,(y+Y)/2
    i=max(0,min(W-width,cx-width/2));j=max(0,min(H-height,cy-height/2))
    return [max(0,math.floor(1000*i/W)),max(0,math.floor(1000*j/H)),
            min(1000,math.ceil(1000*(i+width)/W)),min(1000,math.ceil(1000*(j+height)/H))]

def distant(im,pt1,pt2):
    if pt1["percent"]!=pt2["percent"] or pt1["value"]==pt2["value"]:return False
    v=pt1["vertical"]
    dim=2 if v else 3
    a,b=pt1["bar"],pt2["bar"]
    if abs(a[dim-2]-b[dim-2])<.235*im.size[dim-2]:return False
    if abs(a[5-dim]*pt2["value"]-b[5-dim]*pt1["value"])>2*(pt1["value"]+pt2["value"]):return False
    r,s=[rect_xy(view(im,p),im) for p in (pt1,pt2)]
    return (real.coverage(r,s)==0 and real.coverage(r,pt1["ink"])==1
            and real.coverage(s,pt2["ink"])==1)

def nearby(im,p,q):
    if p["value"]==q["value"] or p["percent"]!=q["percent"]:return None
    i=3 if p["vertical"] else 2
    if abs(p["bar"][i]*q["value"]-q["bar"][i]*p["value"])>2*(p["value"]+q["value"]):return None
    x,y,X,Y=map(int,(min(p["ink"][0],q["ink"][0]),min(p["ink"][1],q["ink"][1]),
                      max(p["ink"][2],q["ink"][2]),max(p["ink"][3],q["ink"][3])))
    W,H=im.size
    if X-x>W*.225 or Y-y>H*.225:return None
    pad=60
    return [max(0,math.floor((x-pad)*1000/W)),max(0,math.floor((y-pad)*1000/H)),
            min(1000,math.ceil((X+pad)*1000/W)),min(1000,math.ceil((Y+pad)*1000/H))]
