import json,unittest,copy
from PIL import Image
from zoomrl.chart_data import choose
from zoomrl.chart_open import rollout,assign,replay_open,begin,image_count
from zoomrl.vp_calibrate import start,LIMIT
from zoomrl.vp_verify import visual_tokens
from zoomrl.rl2 import credit

def zoom(b):
    return "<tool_call>"+json.dumps({"name":"zoom","arguments":{"bbox_2d":b}})+"</tool_call>"

def gen(schedule):
    def respond(histories,mode,limits):
        replies=[]
        for h,b in zip(histories,limits):
            i=image_count(h)-1
            answer,length=schedule[i]
            v=sum(visual_tokens(*c["image"].size) for t in h if isinstance(t.get("content"),list) for c in t["content"] if c["type"]=="image")
            replies.append(dict(text=answer,generated=min(b,length),eos=b>=length,visual=v))
        return replies
    return respond

class TestChart(unittest.TestCase):
    def setUp(self):
        self.row=dict(sample_id="q",question="How many?",group="count",answer="four",bbox=None)
        self.pair=(Image.new("RGB",(800,800),"white"),Image.new("RGB",(384,384),"white"))
    def test_more_than_one(self):
        boxes=[[0,0,500,500],[500,500,1000,1000],[200,200,400,400]]
        rows=rollout([self.row],[self.pair],"box",gen([(zoom(b),30) for b in boxes]+[("4",2)]))
        self.assertEqual(len(rows),4)
        for r in rows:
            self.assertTrue(r["correct"])
            self.assertEqual(len(r["calls"]),3)
            self.assertEqual(r["calls"][1]["rect"],[400,400,800,800])
            self.assertEqual([image_count(h) for h,t in replay_open(self.row,self.pair,r)],[1,2,3,4])
    def test_limit(self):
        z=zoom([0,0,500,500])
        for step in [32,37]:
            r=rollout([self.row],[self.pair],"greedy",gen([(z,step)]*5))[0]
            self.assertEqual(sum(t["generated"] for t in r["turns"]),LIMIT)
            self.assertFalse(r["correct"])
            self.assertEqual(r["reason"],"truncated")
    def test_bad_and_disabled(self):
        v=self.pair[1]
        self.assertEqual(begin(v,"Q","preview"),start(v,"Q","preview"))
        for mode,why in [("greedy","invalid_coordinates"),("preview","invalid_or_repeated")]:
            r=rollout([self.row],[self.pair],mode,gen([(zoom([200,2,1,1]),4)]))[0]
            self.assertEqual(r["reason"],why)
            self.assertFalse(r["calls"])
    def test_fee(self):
        rows=[dict(id="q",draw=i,reason="answer",correct=i==2,calls=[{"x":1}]*int(i>=2),
                   call={"x":1} if i>=2 else None,turns=[dict(generated=1)]) for i in range(4)]
        other=copy.deepcopy(rows)
        assign(rows)
        credit(other,"F")
        self.assertEqual(rows,other)
        rows[2]["calls"]*=2
        assign(rows)
        self.assertEqual(rows[2]["reward"],.8)
        rows[2]["correct"]=False
        assign(rows)
        self.assertTrue(all(r["adv"]==0 for r in rows))
        rows[2]["reason"]="truncated"
        assign(rows)
        self.assertEqual(rows[2]["reward"],-.25)
    def test_select(self):
        for a in ("yes","No","5.32","XX YY","5%"):self.assertIsNone(choose("Q",a))
        self.assertEqual(choose("How many dots?","8"),"count")
