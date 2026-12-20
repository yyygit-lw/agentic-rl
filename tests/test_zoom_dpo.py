import math
import unittest
from zoomrl.dpo_data import choose
from zoomrl.dpo_train import dpo_loss,action_sums,BETA


def option(distance,hit,n=40):
    return dict(distance=distance,hit=hit,tokens=[0]*n,rect=[1,2,3,4])


class PairTest(unittest.TestCase):
    def test_same_length_first(self):
        a,b,c=option(.1,True),option(.8,False,39),option(.95,False)
        self.assertEqual(choose([a,b,c]),(a,c))

    def test_exclusion(self):
        self.assertIsNone(choose([option(.35,True),option(.52,False)]))
        self.assertIsNone(choose([option(.02,True),option(.4,True)]))
        self.assertIsNone(choose([option(.5,False),option(.8,False)]))
        self.assertIsNone(choose([option(.02,True),option(.48,False)]))

    def test_prefer_hard_negative(self):
        a,b,c=option(.1,True),option(.9,False),option(2.,False)
        self.assertEqual(choose([a,b,c]),(a,b))


class ObjectiveTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires the agentic environment")
        self.t=torch

    def test_direction(self):
        t=self.t
        scores=t.tensor([[-2.,-4.],[-1.,-1.]],requires_grad=True)
        ref=scores.detach().clone().requires_grad_(True)
        loss,margin=dpo_loss(scores,ref)
        self.assertAlmostEqual(loss.item(),math.log(2))
        self.assertEqual(margin.tolist(),[0.,0.])
        loss.backward()
        self.assertIsNone(ref.grad)
        t.testing.assert_close(scores.grad,t.tensor([[-BETA/4,BETA/4]]*2))
        better,_=dpo_loss(scores+t.tensor([[1.,0.]]),ref)
        self.assertLess(better.item(),loss.item())

    def test_alignment_padding(self):
        t=self.t
        logits=t.randn(2,4,7,requires_grad=True)
        labels=t.tensor([[2,5,-100],[1,0,6]])
        scores=action_sums(logits,labels)
        dist=logits.log_softmax(-1)
        target=t.stack([dist[0,0,2]+dist[0,1,5],dist[1,0,1]+dist[1,1,0]+dist[1,2,6]])
        t.testing.assert_close(scores,target)
        scores.sum().backward()
        self.assertEqual(logits.grad[0,2:].abs().sum().item(),0.)
        self.assertEqual(logits.grad[1,3:].abs().sum().item(),0.)
