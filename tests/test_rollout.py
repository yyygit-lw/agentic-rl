"""Small offline fixtures. No network, model or saved predictions required."""
import json
import unittest

from PIL import Image
from zoomrl.analyze_rollout import advantages, group_stats, reward
from zoomrl.analyze_real import visual_tokens
from zoomrl.rollout import G, play, schedule


class TestRollout(unittest.TestCase):
    def setUp(self):
        self.task = dict(sample_id="example",group="digits",status="contained",question="Which number?",
                         answer="007",bbox=[10,10,30,30],width="384",height="384")
        self.full = Image.new("RGB",(384,384))
        self.zoom = "<tool_call>"+json.dumps(dict(name="zoom",arguments=dict(bbox_2d=[0,0,200,200])))+"</tool_call>"

    def simulate(self,*answers,mode="box"):
        replies = iter(answers)
        def generate(history,kind,left,sample):
            self.assertEqual(sample,mode=="box")
            self.assertEqual(kind,None if mode=="preview" else "box")
            self.assertEqual([c["type"] for c in history[0]["content"]],["image","text"])
            self.assertNotIn("007",history[0]["content"][1]["text"])
            if len(history)>1:
                self.assertEqual(history[2]["role"],"tool")
                self.assertEqual(history[2]["content"][0]["type"],"image")
            return dict(generated=9,eos=True,text=next(replies))
        return play(self.full,self.task,mode,generate)

    def test_narrow_preview(self):
        self.assertEqual(visual_tokens(384,160),78)
        self.assertEqual(visual_tokens(384,256),96)
        self.assertEqual(visual_tokens(384,384),144)

    def test_correctness_and_cost(self):
        win = self.simulate(self.zoom,"007")
        miss = self.simulate(self.zoom,"7")
        self.assertEqual((win["call"]["coverage"],reward(win),reward(miss)),(1,0.9,-0.1))
        self.assertEqual(reward(miss,"A"),0)
        mixed = group_stats([win,miss,miss,miss])
        self.assertTrue(mixed["mixed_hit"])
        self.assertTrue(mixed["pass4"])
        self.assertFalse(mixed["wrong_spread_B"])
        a = advantages([0.9,-0.1,-0.1,-0.1])
        self.assertAlmostEqual(sum(a),0)
        self.assertAlmostEqual(a[0],1.5,places=3)

    def test_wrong_but_nonzero_variance(self):
        direct = self.simulate("7")
        zoom = self.simulate(self.zoom,"7")
        invalid = self.simulate(self.zoom,self.zoom)
        self.assertEqual(reward(invalid),-0.25)
        cost = group_stats([direct,zoom,zoom,zoom])
        self.assertTrue(cost["all_wrong"] and cost["wrong_cost_only"])
        self.assertFalse(cost["spread_A"] or cost["mixed"])
        self.assertTrue(group_stats([invalid,zoom,zoom,zoom])["wrong_format"])
        self.assertEqual(advantages([-0.1]*4),[0]*4)

    def test_diagnostics_excluded(self):
        for mode in ("preview","box_ref"):
            diag = self.simulate("007",mode=mode)
            with self.assertRaises(AssertionError):
                reward(diag)
        self.assertEqual(len({seed for i in range(40) for mode,draw,seed in schedule(i)
                              if mode=="box"}),40*G)

    def test_truncated_and_bad_coordinates(self):
        invalid = self.simulate(self.zoom.replace("200, 200","0, 0"))
        self.assertEqual(invalid["reason"],"invalid_coordinates")
        r = play(self.full,self.task,"box",
                 lambda hist,k,left,s: dict(text="007",eos=False,generated=left))
        self.assertFalse(r["correct"])
        self.assertEqual(reward(r),-0.25)


if __name__=="__main__":
    unittest.main()
