import unittest
from zoomrl.rl_eval import grammar,match
from zoomrl.rl_metrics import paired,randomize

def stub(i,call,correct):
    return dict(id=str(i),call=dict(coverage=None) if call else None,correct=correct,
                turns=[dict(visual=100,generated=3)]*int(1+call),reason="answer")

class Controls(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(grammar("0"),{","})
        self.assertEqual(grammar("999, 999, "),{"1"})
        self.assertEqual(grammar("999, 999, 1000, 1000"),{"]"})
        self.assertNotIn("]",grammar("999, 30, 1000, 30"))
        self.assertIn("]",grammar("999, 30, 1000, 31"))

    def test_paired(self):
        v=paired([1,1,0,1],[1,0,1,0],100)
        self.assertEqual((v["win"],v["loss"],v["pp"]),(2,1,25))

    def test_random_budget(self):
        f=[stub(i,True,True) for i in range(6)]
        d=[stub(i,False,False) for i in range(6)]
        r,draws=randomize(f[:2]+d[2:],f,d,40)
        self.assertFalse(r["degenerate"])
        self.assertAlmostEqual(r["expected"],1/3)
        self.assertAlmostEqual(r["delta"]["pp"],0)
        self.assertTrue(all(x["calls"]==2 and x["p50_ms"] is None for x in draws))
        self.assertTrue(randomize(d,f,d,4)[0]["degenerate"])

    def test_match(self):
        image=dict(width=1200,height=1200)
        self.assertEqual(match([image],[dict(stub(0,False,True),turns=[dict(visual=225,generated=4)])]),480)

    def test_b25_branch_order(self):
        from zoomrl.rl_early_report import simulate
        f=[stub(i,True,True) for i in range(3)]
        d=[stub(i,False,False) for i in range(3)]
        rnd,_=simulate({"free":f[:1]+d[1:],"preview":d,"forced":f})
        self.assertEqual(rnd["mean"]["calls"],1)
        self.assertAlmostEqual(rnd["expected"],1/3)
