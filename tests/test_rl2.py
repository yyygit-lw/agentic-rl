import unittest
from zoomrl.rl2 import credit,mix

def group(success=(False,False,False,False)):
    return [dict(id="q",draw=i,call={"box":1} if i%2 else None,reason="answer",
                 correct=ok,turns=[{"generated":2}]) for i,ok in enumerate(success)]

class CostTest(unittest.TestCase):
    def test_all_wrong(self):
        z=group()
        for arm,fee in (("A",0),("B",.1),("L",.02),("F",0)):
            credit(z,arm)
            self.assertEqual([r["reward"] for r in z],[0,-fee,0,-fee])
            self.assertAlmostEqual(sum(r["adv"] for r in z),0)
            self.assertEqual(mix(z)["cost_only_candidates"],1)
            if fee:self.assertAlmostEqual(z[0]["adv"],(fee/2)/(fee/(3**.5)+.0001))
            else:self.assertTrue(all(r["adv"]==0 for r in z))

    def test_invalid(self):
        z=group()
        z[1]["reason"]="truncated"
        credit(z,"F")
        self.assertEqual([r["reward"] for r in z],[0,-.25,0,0])
        self.assertEqual(mix(z)["cost_only_candidates"],0)
        self.assertGreater(z[0]["adv"],0)

    def test_f_is_b_if_success(self):
        for outcome in [(True,False,True,True),(False,True,False,False),(True,)*4]:
            z=group(outcome)
            credit(z,"B")
            a=[r["adv"] for r in z]
            credit(z,"F")
            self.assertEqual([r["adv"] for r in z],a)
            self.assertEqual(mix(z)["both_mixed"],int(not all(outcome)))

    def test_isolation(self):
        z=group()+group((True,False,False,False))
        credit(z,"F")
        self.assertEqual(z[1]["reward"],0)
        self.assertEqual(z[5]["reward"],-.1)
        z[3]["id"]="wrong"
        with self.assertRaises(AssertionError):credit(z,"L")

    def test_selecting_good_and_bad_cases(self):
        from zoomrl.rl2_stats import counterfactual
        def row(i,correct,tool):
            return dict(id=str(i),call={"coverage":None} if tool else None,reason="answer",
                        correct=correct,turns=[dict(generated=3,visual=80)])
        direct=[row(0,False,False),row(1,True,False)]
        forced=[row(0,True,True),row(1,False,True)]
        good,_=counterfactual(dict(free=[forced[0],direct[1]],forced=forced,preview=direct))
        bad,_=counterfactual(dict(free=[direct[0],forced[1]],forced=forced,preview=direct))
        self.assertEqual(good["policy"],2)
        self.assertEqual(bad["policy"],0)
        self.assertEqual(good["trigger_pp"],50)
        self.assertEqual(bad["trigger_pp"],-50)
        self.assertEqual(good["expected_ok"],1)
        self.assertEqual(good["rescued"],1)
        self.assertEqual(bad["harmed"],1)
