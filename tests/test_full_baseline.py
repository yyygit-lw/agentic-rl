"""Offline checks of mixed-size image routing, fixed controls and per-question metrics."""
import json
import unittest
from PIL import Image

from zoomrl import real
from zoomrl.vp_full import MODES,play_batch,validate_order,visual_tokens
from zoomrl.vp_full_audit import check
from zoomrl.vp_full_metrics import process


def tool(box):
    return "<tool_call>"+json.dumps(dict(name="zoom",arguments=dict(bbox_2d=box)))+"</tool_call>"


class FullBaseline(unittest.TestCase):
    def setUp(self):
        self.tasks=[
            dict(sample_id="u",group="count",question="Count?",answer="three",bbox=[40,40,60,60],
                 width=768,height=512),
            dict(sample_id="v",group="digits",question="Code?",answer="007",bbox=None,width=512,height=768)]
        self.images=[]
        for t,color in zip(self.tasks,("red","blue")):
            img=Image.new("RGB",(t["width"],t["height"]),color)
            self.images.append((img,real.resize(img,384)))

    def runner(self,histories,mode,budgets):
        responses=[]
        for i,h in enumerate(histories):
            image=h[0]["content"][0]["image"]
            red=image.getpixel((0,0))==(255,0,0)
            self.assertNotIn("three",h[0]["content"][1]["text"])
            self.assertNotIn("007",h[0]["content"][1]["text"])
            if len(h)>1:
                crop=h[-1]["content"][0]["image"]
                self.assertEqual(crop.getpixel((0,0)),image.getpixel((0,0)))
                raw="3" if red else "007"
            elif mode=="preview":
                raw="1" if red else "007"
            elif mode=="greedy":
                raw=tool([0,0,400,400]) if red else "7"
            elif i in (1,3,4):
                raw=tool([0,0,400,400])
            else:
                raw="0"
            size=sum(visual_tokens(*c["image"].size) for msg in h if msg["role"]!="assistant"
                     for c in msg["content"] if c["type"]=="image")
            responses.append(dict(text=raw,visual=size,generated=2,eos=True,token_ids=[1,151645]))
        return responses

    def test_routing(self):
        rows=[r for m in MODES for r in play_batch(self.tasks,self.images,m,self.runner)]
        validate_order(rows,self.tasks)
        estimates=[]
        for t in self.tasks:
            matched=[r for r in rows if r["id"]==t["sample_id"]]
            counts=check(t,json.loads(json.dumps(matched)))
            self.assertEqual(counts["box"],4)
            estimates.append((t,matched))
        metrics,_,draws=process("train",estimates)
        self.assertEqual(len(draws),8)
        m=metrics["all"]
        self.assertEqual((m["preview"],m["greedy"],m["hits"],m["mixed"],m["ref"]),(1,1,3,2,1))
        self.assertEqual((m["paired"]["rescued"],m["paired"]["regressed"]),(1,1))
        self.assertEqual(m["both_and_success"],2)
        self.assertEqual(process("test",estimates)[2],[])

    def test_no_oracle_without_box(self):
        def forbidden(*args):
            self.fail("unmarked question reached generation")
        self.assertEqual(play_batch(self.tasks[1:],self.images[1:],"box_ref",forbidden),[])

    def test_rejects_misordered_ids(self):
        rows=[r for m in MODES for r in play_batch(self.tasks,self.images,m,self.runner)]
        rows[0],rows[1]=rows[1],rows[0]
        with self.assertRaises(AssertionError):
            validate_order(rows,self.tasks)


if __name__=="__main__":
    unittest.main()
