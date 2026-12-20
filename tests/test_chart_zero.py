"""Charging 0.00 must remove only the fee, including after a repeated zoom."""
import copy
import unittest
from zoomrl.chart_zero import zero_reward
from zoomrl.chart_open import assign

def group(n_correct=2):
    return [dict(id="q",draw=i,correct=i<n_correct,reason="answer",call={"args":i} if i else None,
                 calls=[{"args":j} for j in range(i)],turns=[{"generated":2}]*(i+1)) for i in range(4)]

class TestZeroFee(unittest.TestCase):
    def test_any_call_count(self):
        rows=group()
        zero_reward(rows)
        self.assertEqual([r["reward"] for r in rows],[1.,1.,0.,0.])
        self.assertEqual([r["length"] for r in rows],[2,4,6,8])
        self.assertAlmostEqual(sum(r["adv"] for r in rows),0.)
        self.assertEqual(rows[0]["adv"],rows[1]["adv"])
        self.assertEqual(rows[2]["adv"],rows[3]["adv"])

    def test_all_wrong_is_unchanged_including_invalid(self):
        rows=group(0)
        rows[3]["reason"]="truncated"
        reference=copy.deepcopy(rows)
        assign(reference)
        zero_reward(rows)
        self.assertEqual(rows,reference)
        self.assertEqual(rows[3]["reward"],-.25)

    def test_all_correct_no_cost_gradient(self):
        rows=group(4)
        reference=copy.deepcopy(rows)
        assign(reference)
        self.assertGreater(reference[0]["adv"],0)
        zero_reward(rows)
        self.assertTrue(all(r["adv"]==0 for r in rows))
