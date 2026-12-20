import unittest,copy
from zoomrl.rl3_stats import detail,monitor,contrast
from zoomrl.rl2 import credit
from zoomrl.rl3_fresh import QUOTA

def row(i,call,ok,coverage):
    return dict(id=str(i),group="count",reason="answer",correct=ok,call=dict(coverage=coverage) if call else None,
                turns=[dict(visual=96,generated=4)]*(1+int(call)))

class LongRun(unittest.TestCase):
    def test_coverage(self):
        a=[row(0,True,True,.5),row(1,True,True,.49),row(2,True,False,1),row(3,False,True,None),
           row(4,True,True,None)]
        d=detail(a,{"0","1","2","3"})
        self.assertEqual([d[k] for k in ("measured_calls","hits","read","calls")],[3,2,1,4])
        self.assertAlmostEqual(d["hit_rate"],2/3)
        self.assertEqual(d["read_rate"],.5)
        self.assertIsNone(detail([a[3]],{"3"})["read_rate"])

    def test_mask_and_replay(self):
        items=[dict(sample_id=str(i),group="count") for i in range(2)]
        c=[row(0,False,False,None),row(1,False,True,None)]
        b=[row(0,True,True,None),row(1,True,False,None)]
        free=[row(0,True,False,None),c[1]]
        _,score,draws=monitor(items,dict(free=free,forced=b,preview=c))
        self.assertEqual(len(draws),1000)
        self.assertEqual(score["expected_ok"],1)
        self.assertEqual(score["policy"],2)
        self.assertEqual((score["free_pp"],score["trigger_pp"]),(0,50))
        for f in [b,c]:
            _,score,draws=monitor(items,dict(free=f,forced=b,preview=c))
            self.assertEqual(draws,[])
            self.assertNotIn("trigger_pp",score)
        with self.assertRaises(AssertionError):
            monitor(items,dict(free=free,forced=c,preview=b))

    def test_seed_and_budget(self):
        self.assertEqual(sum(QUOTA.values()),180)
        self.assertEqual(contrast([.1]*10)["pp"],10)

    def test_reward_semantics(self):
        g=[dict(row(i,i%2,False,None),draw=i,id="a") for i in range(4)]
        credit(g,"F")
        self.assertTrue(all(r["adv"]==0 for r in g))
        g[1]["correct"]=True
        credit(g,"F")
        self.assertEqual([r["reward"] for r in g],[0,.9,0,-.1])
