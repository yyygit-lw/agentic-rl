import unittest
from PIL import Image

from zoomrl.chart_open import rollout,visual_tokens
from zoomrl.sft_baseline import given_two
from zoomrl.sft_base_report import cluster_pair,hits,numeric_rescue
from zoomrl.sft_union import union

class Stub:
    def encode(self,text,add_special_tokens):return [7]*39
    def convert_tokens_to_ids(self,text):return 9

class TestFrozen(unittest.TestCase):
    def test_union_does_not_depend_on_order(self):
        boxes=[[720,33,860,364],[230,176,324,780]]
        self.assertEqual(union(boxes),[230,33,860,780])
        self.assertEqual(union(boxes),union(boxes[::-1]))

    def test_format_sensitivity(self):
        def recover(x):
            return numeric_rescue(dict(reason="bad_format",turns=[dict(text=x)]),"1493")
        self.assertTrue(recover("1 493"))
        self.assertTrue(recover("1,493.0"))
        self.assertFalse(recover("1.493"))
        self.assertFalse(recover("1400 + 93 = 1493"))

    def test_scripted_diagnostic(self):
        full=Image.new("RGB",(800,600),"white")
        view=Image.new("RGB",(384,288),"white")
        q=dict(question="Question?",sample_id="sample",answer="12345",group="digits",
               refs=[[0,0,200,200],[600,500,800,700]])
        def model(histories,mode,limits):
            self.assertEqual(limits,[48])
            self.assertEqual(len(histories),1)
            h=histories[0]
            self.assertEqual([m["role"] for m in h],["user","assistant","tool","assistant","tool"])
            self.assertNotIn("12345",str(h))
            self.assertEqual([m["tool_calls"][0]["function"]["arguments"]["bbox_2d"]
                              for m in h if m["role"]=="assistant"],q["refs"])
            v=sum(visual_tokens(*m["content"][0]["image"].size) for m in h if m["role"]!="assistant")
            return [dict(text="12345",generated=3,eos=True,visual=v)]
        row,=rollout([q],[(full,view)],"greedy",given_two(model,Stub(),[q]))
        self.assertTrue(row["correct"])
        self.assertEqual(len(row["calls"]),2)
        self.assertTrue(all(z.get("scripted") for z in row["turns"][:2]))
        self.assertNotIn("scripted",row["turns"][2])

    def test_coverage_ignores_repeated_area(self):
        e=dict(q=dict(points=[dict(ink=[5,6,8,9]),dict(ink=[40,40,58,55])]),
               greedy=dict(calls=[dict(rect=r) for r in [[0,0,7,10],[1,1,12,15],[0,0,11,10],[32,39,70,60]]]))
        self.assertEqual(hits(e),[0,1,1,2])

    def test_cluster_pair(self):
        items=[dict(q=dict(source=source),p=dict(correct=x),g=dict(correct=y))
               for source,x,y in [("a",0,1),("a",0,1),("b",1,0),("b",0,0)]]
        stats=cluster_pair(items,"g","p",500)
        self.assertEqual([stats[k] for k in ("win","loss","n","charts","pp")],[2,1,4,2,25])
        self.assertEqual((stats["lo"],stats["hi"]),(-50,100))
