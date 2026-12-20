import unittest
from PIL import Image
from zoomrl.rl_core import assign,replay
from zoomrl import real

def group():
    return [dict(id="i",draw=i,pred="2",reason="answer",correct=i<2,call={"args":True} if i%2 else None,
                 turns=[dict(generated=2,token_ids=[1,2])]) for i in range(4)]

class Policy(unittest.TestCase):
    def test_group(self):
        rows=group()
        assign(rows,"B")
        self.assertEqual([r["reward"] for r in rows],[1,.9,0,-.1])
        std=(1.01/3)**.5
        self.assertAlmostEqual(rows[0]["adv"],.55/(std+1e-4))
        self.assertAlmostEqual(sum(r["adv"] for r in rows),0)
        assign(rows,"A")
        self.assertEqual([r["reward"] for r in rows],[1,1,0,0])
        rows[-1]["reason"]="truncated"
        assign(rows,"B")
        self.assertEqual(rows[-1]["reward"],-.25)

    def test_constant(self):
        rows=group()
        for r in rows: r["correct"]=False
        assign(rows,"A")
        self.assertEqual([r["adv"] for r in rows],[0]*4)
        assign(rows,"B")
        self.assertGreater(rows[0]["adv"],0)
        rows[2]["id"]="j"
        with self.assertRaises(AssertionError): assign(rows,"B")

    def test_history(self):
        full=Image.new("RGB",(1024,1024),"red")
        view=Image.new("RGB",(384,384),"blue")
        task=dict(sample_id="i",question="Count?")
        r=group()[1]
        r["call"]=real.add_crop([],full,"box",dict(bbox_2d=[0,0,250,250]))
        r["turns"].append(dict(generated=1,token_ids=[12]))
        it=replay(task,(full,view),r)
        first,_=next(it)
        self.assertEqual(len(first),1)
        second,_=next(it)
        self.assertEqual([x["role"] for x in second],["user","assistant","tool"])
        self.assertEqual(second[-1]["content"][0]["image"].getpixel((0,0)),(255,0,0))
        r["call"]["crop_sha256"]="swapped"
        with self.assertRaises(AssertionError): list(replay(task,(full,view),r))
