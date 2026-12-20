"""Tests for small zoom costs, preserving absolute reward scales in homogeneous groups."""
import unittest
from zoomrl.chart_grpo_full import priced,policy_stats

def record(i,calls,correct=True,valid=True):
    cs=[{"rect":[10*j,0,10*j+8,10]} for j in range(calls)]
    return dict(id="q",draw=i,reason="answer" if valid else "invalid_coordinates",
                calls=cs,call=cs[0] if cs else None,correct=correct,
                turns=[dict(generated=8,visual=100) for _ in range(calls+1)])

class TestSmallCost(unittest.TestCase):
    def test_cost_per_executed_zoom(self):
        batch=[record(i,i) for i in range(4)]
        priced(batch)
        self.assertEqual([r["reward"] for r in batch],[1.,.99,.98,.97])
        self.assertTrue(all(a["adv"]>b["adv"] for a,b in zip(batch,batch[1:])))
        self.assertEqual(policy_stats(batch)["fee_only"],1)
        self.assertAlmostEqual(sum(r["adv"] for r in batch),0)

    def test_tiny_gap_is_not_amplified(self):
        for correct in (True,False):
            batch=[record(i,1+int(i==3),correct) for i in range(4)]
            priced(batch)
            self.assertLess(max(abs(r["adv"]) for r in batch),.0151)
            self.assertGreater(batch[0]["adv"],0)
            self.assertLess(batch[3]["adv"],0)
            self.assertEqual(batch[3]["length"],24)

    def test_task_priority_and_invalid(self):
        batch=[record(0,2),record(1,0,False),record(2,1,False),record(3,1,False,False)]
        priced(batch)
        self.assertEqual([r["reward"] for r in batch],[.98,0.,-.01,-.26])
        self.assertGreater(batch[0]["adv"],1)
        self.assertLess(batch[1]["adv"],0)
        self.assertEqual(policy_stats(batch)["fee_only"],0)

    def test_equal_paths_no_signal(self):
        batch=[record(i,2) for i in range(4)]
        priced(batch)
        self.assertEqual([x["adv"] for x in batch],[0,0,0,0])
        self.assertEqual(policy_stats(batch)["active"],0)
