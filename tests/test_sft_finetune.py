"""Offline checks on learning rate, answer/action balance and the validation comparison."""
import unittest
from zoomrl.sft_finetune import span_weights,lr_at,STEPS,WARM,PEAK,BATCH,N
from zoomrl.sft_results import info

class TestFineTune(unittest.TestCase):
    def test_decay_and_tail(self):
        self.assertEqual((STEPS,N-(STEPS-1)*BATCH),(966,5))
        self.assertAlmostEqual(lr_at(WARM),PEAK)
        self.assertAlmostEqual(lr_at(STEPS),.1*PEAK)
        self.assertTrue(all(lr_at(i)<lr_at(i+1) for i in range(1,WARM)))
        self.assertTrue(all(lr_at(i)>lr_at(i+1) for i in range(WARM,STEPS)))
        with self.assertRaises(ValueError):lr_at(0)

    def test_balance_and_shift(self):
        positions,ids,weights,n=span_weights([-100,-100,3,4,-100,5,6,-100,7,8,9],[2,2,3])
        self.assertEqual(positions,[1,2,4,5,7,8,9])
        self.assertEqual(ids,[3,4,5,6,7,8,9])
        self.assertEqual(n,4)
        self.assertAlmostEqual(sum(weights[:n]),.5)
        self.assertAlmostEqual(sum(weights[n:]),.5)
        self.assertEqual(span_weights([-100,4,1],[2]),([0,1],[4,1],[.5,.5],0))
        with self.assertRaises(AssertionError):span_weights([-100,1,2],[1])

    def test_second_zoom_adds_information(self):
        question=dict(points=[dict(ink=[10,10,16,16]),dict(ink=[50,50,57,55])],
                      answer="8",boxes=[[],[]])
        def entry(rects):
            calls=[dict(rect=x) for x in rects]
            return dict(q=question,sft_greedy=dict(correct=True,pred="8",reason="answer",
                turns=[dict(visual=90,generated=3)],call=calls[0],calls=calls))
        a=[4,4,28,28];b=[47,48,68,70];c=[0,0,70,70]
        stats=info([entry([a,b]),entry([a,a]),entry([c]),entry([a])],"sft_greedy")
        self.assertEqual((stats["two_targets"],stats["extra_target"],stats["completed_pair"]),(2,1,1))
        self.assertEqual((stats["once"],stats["multi"],stats["repeats"]),(2,2,1))
