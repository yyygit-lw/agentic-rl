"""SFT boundaries and blinded mixed-answer training / evaluation without a GPU."""
import json
import unittest
from PIL import Image
from zoomrl import mix_train as sft, mix_policy as pol
from zoomrl.chart_grpo_train import check_rows
from zoomrl.chart_open import visual_tokens

class MixTraining(unittest.TestCase):
    def test_steps_and_tail(self):
        self.assertEqual((sft.STEPS,sft.N%sft.BATCH),(1607,11))
        self.assertEqual((pol.END,pol.SIZES["rl"]%pol.BA),(688,6))
        self.assertEqual(sft.schedule(sft.WARM),sft.LR)
        self.assertAlmostEqual(sft.schedule(sft.STEPS),.1*sft.LR)
        with self.assertRaises(ValueError):sft.schedule(sft.STEPS+1)

    def test_no_test_entry(self):
        for name in ("test","native_test","train","../test"):
            with self.assertRaises(ValueError):pol.tasks(name)

    def test_collect_word_count_and_cost(self):
        tasks=[dict(sample_id=str(i),question=f"Question {i}",answer=a,group=g,pair=None,op=None)
               for i,(a,g) in enumerate([("Tuscany","word"),("3","count"),("BLUE","color"),
                                         ("18","digits"),("GREY","color"),("Germany","word")])]
        pairs=[(Image.new("RGB",(800,600)),Image.new("RGB",(384,288))) for _ in tasks]
        answers=["tuscany","three","blue","18","gray","germany"]
        zoom="<tool_call>"+json.dumps(dict(name="zoom",arguments=dict(bbox_2d=[100,100,350,350])))+"</tool_call>"
        def gen(histories,mode,limits):
            turns=[]
            for j,h in enumerate(histories):
                q=h[0]["content"][1]["text"].split("\n")[-1]
                i=int(q.split()[-1])
                self.assertEqual(q,tasks[i]["question"])
                self.assertNotIn("Tuscany",str(h))
                v=sum(visual_tokens(*p["image"].size) for m in h if isinstance(m["content"],list)
                      for p in m["content"] if p["type"]=="image")
                text=answers[i]
                if mode=="box" and len(h)==1:
                    text=[text,"incorrect",zoom,"bad format"][j%4]
                turns.append(dict(visual=v,generated=2,token_ids=[1,2],old_logp=[-0.4,-0.3],text=text,eos=True))
            return turns
        rows=pol.collect(tasks,pairs,gen,True)
        self.assertEqual(len(rows),24)
        check_rows(tasks,pairs,rows)
        pol.priced(rows)
        self.assertEqual(pol.policy_stats(rows)["mixed"],6)
        for group in pol.groups(rows):
            self.assertEqual([r["reward"] for r in group],[1.,0.,.99,-.25])
        test=pol.collect(tasks,pairs,gen,False)
        for t,r,p in zip(tasks,test,pairs):
            pol.verify(t,r,p,True,"greedy")
        self.assertEqual(pol.detail(tasks,test)["overall"]["ok"],6)
        for full,view in pairs:
            full.close()
            view.close()
