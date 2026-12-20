"""Data preparation and batched action flow regression tests. CPU only."""
import unittest
import json
from PIL import Image
from zoomrl.vp_data import canonical,category,qkey
from zoomrl.vp_calibrate import modes,play
from zoomrl.vp_analyze import group


class CandidateTests(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(category("How many clocks?", "three"),"count")
        self.assertEqual(canonical(" Three. ","count"),"3")
        self.assertNotEqual(canonical("three","word"),"3")
        self.assertNotEqual(canonical("007","digits"),"7")
        self.assertEqual(canonical("Grey","color"),"gray")
        self.assertEqual(category("What colour is the car?","red"),"color")
        self.assertIsNone(category("What time is it?","two o'clock"))
        self.assertEqual(qkey(" How   many cats?"),qkey("how many cats"))

    def test_batch_routing(self):
        t=dict(sample_id="private_id",question="How many clocks?",group="count",answer="Three.",bbox=None)
        self.assertEqual(modes(t),["preview","box"])
        def zoom(coords):
            return "<tool_call>"+json.dumps(dict(name="zoom",arguments=dict(bbox_2d=coords)))+"</tool_call>"
        z=zoom([0,0,250,300])
        def generate(batch,mode,limits):
            for hist in batch:
                text=hist[0]["content"][1]["text"]
                self.assertNotIn(t["answer"],text)
                self.assertNotIn(t["sample_id"],text)
                self.assertNotIn("bbox=None",text)
            if len(batch)==4:
                self.assertEqual(len({id(h) for h in batch}),4)
                replies=["0",z,zoom([0,0,0,200]),z]
            else:
                self.assertEqual(len(batch),2)
                self.assertEqual(limits,[123,123])
                self.assertEqual([h[-1]["role"] for h in batch],["tool","tool"])
                replies=["3",z]
            return [dict(text=a,generated=5,eos=True,visual=96) for a in replies]
        img=Image.new("RGB",(768,512))
        out=play(img,t,"box",generate)
        self.assertEqual([r["reason"] for r in out],["answer","answer","invalid_coordinates","invalid_or_repeated"])
        self.assertIsNone(out[1]["call"]["coverage"])
        s=group(t,dict(correct=False),out,None)
        self.assertTrue(s["mixed"] and s["zoom_beats_direct"])
        self.assertEqual((s["hits"],s["direct"],s["calls"],s["valid_calls"],s["invalid"]),(1,1,2,1,2))
        self.assertEqual((s["aliases"],s["checked_calls"]),(1,0))

    def test_only_cost_signal(self):
        draws=[dict(mode="box",turns=[dict(visual=100,generated=2)],pred="0",reason="answer",
                    correct=False,call={"coverage":None} if i else None) for i in range(4)]
        s=group(dict(answer="7",bbox=None),dict(correct=False),draws,None)
        self.assertTrue(s["wrong_cost_only"] and s["spread_B"])
        self.assertFalse(s["mixed"] or s["spread_A"] or s["both_and_success"])


if __name__=="__main__":
    unittest.main()
