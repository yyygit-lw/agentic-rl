import unittest
from collections import Counter
from zoomrl.chart_grpo import groups,metrics,score
from zoomrl.chart_grpo_data import assign,pair_id
from zoomrl.chart_grpo_train import policy_loss

def episode(i,ok=False,n=0,invalid=False):
    calls=[dict(rect=[j,0,10,12]) for j in range(n)]
    return dict(id="q",draw=i,reason="bad_format" if invalid else "answer",correct=ok,
                pred=None if invalid else "2",call=calls[0] if calls else None,calls=calls,
                turns=[dict(visual=96,generated=3) for _ in range(n+1)])

class TestChartGRPO(unittest.TestCase):
    def test_same_reward_at_any_number_of_calls(self):
        for correct in (True,False):
            rows=[episode(i,correct,i) for i in range(4)]
            score(rows)
            self.assertTrue(all(r["reward"]==float(correct) and r["adv"]==0 for r in rows))
            self.assertEqual(metrics(rows)["active"],0)

    def test_credit_stays_inside_prompt(self):
        rows=[episode(0,True),episode(1),episode(2,True,2),episode(3,False,2,True)]
        score(rows)
        self.assertEqual([r["reward"] for r in rows],[1,0,1,-.25])
        self.assertAlmostEqual(sum(r["adv"] for r in rows),0)
        self.assertEqual(rows[0]["adv"],rows[2]["adv"])
        self.assertLess(rows[3]["adv"],rows[1]["adv"])
        self.assertEqual([r["length"] for r in rows],[3,3,9,9])
        self.assertEqual(metrics(rows)["mixed"],1)
        rows[3]["id"]="another"
        with self.assertRaises(AssertionError):score(rows)

    def test_invalid_differs_from_wrong(self):
        rows=[episode(i,invalid=(i==1)) for i in range(4)]
        score(rows)
        m=metrics(rows)
        self.assertEqual((m["all_wrong"],m["active"],m["mixed"]),(1,1,0))

    def test_one_chart_one_pair(self):
        p=dict(label="A",value=2,index=0,percent=False)
        q=dict(label="B",value=8,index=1,percent=False)
        self.assertEqual(pair_id([p,q]),pair_id([q,p]))
        banks=[{k:dict(source=str(i),kind=k,points=[p,q]) for k in ("near","far")} for i in range(25)]
        rows=assign(banks)
        self.assertEqual(len(rows),24)
        self.assertEqual(len(set(r["source"] for r in rows)),24)
        for i in range(0,24,8):
            batch=rows[i:i+8]
            self.assertEqual(Counter(t["kind"] for t in batch),{"far":6,"near":2})
            self.assertEqual(Counter(t["answer"] for t in batch),{"6":4,"10":4})

    def test_clip_sign(self):
        try:import torch
        except ImportError:self.skipTest("torch is available in the agentic environment")
        lp=torch.tensor([.5,1.,2.]).log().requires_grad_()
        old=torch.zeros(3)
        positive,_=policy_loss(lp,old,1.)
        negative,_=policy_loss(lp,old,-1.)
        torch.testing.assert_close(positive,torch.tensor([-.5,-1.,-1.2]))
        torch.testing.assert_close(negative,torch.tensor([.8,1.,2.]))
        positive.sum().backward()
        torch.testing.assert_close(lp.grad,torch.tensor([-.5,-1.,0.]))
