"""Tests for optional zoom ablation and paired reporting without GPU or private data."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from zoomrl.generalization import capped, LIMIT
from zoomrl.generalization_report import match_prefix, transitions, subsets

class GeneralizationTest(unittest.TestCase):
    def test_keep_first_turn_then_suppress_zoom(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                assert text=="<tool_call>" and not add_special_tokens
                return [151657]
        model = SimpleNamespace(config={}, generation_config={}, generate=lambda **kw:kw)
        p = SimpleNamespace(tokenizer=Tokenizer())
        with patch("zoomrl.generalization.generate_open",lambda p,m:lambda h,mode,left:m.generate(x=left)):
            fn = capped(p,model,[{"turns":[{"text":"a"}]},{"turns":[{"text":"b"}]}])
            self.assertEqual(fn([[1],[2]],"greedy",[LIMIT,LIMIT]),[{"text":"a"},{"text":"b"}])
            self.assertEqual(fn([[1,2,3]],"greedy",[51]),{"suppress_tokens":[151657],"x":[51]})

    def test_first_image_must_match(self):
        free = dict(id="a",turns=[{"token_ids":[151657]}, {"token_ids":[151657]}, {"token_ids":[19]}],
                    calls=[{"rect":[1,2,3,4]},{"rect":[2,4,5,6]}])
        single = copy.deepcopy(free)
        single["calls"].pop()
        with self.assertRaises(AssertionError):
            match_prefix(free,single)
        single["turns"].pop(1)
        match_prefix(free,single)
        single["calls"][0]["rect"][0] = 3
        with self.assertRaises(AssertionError):
            match_prefix(free,single)

    def test_changes_by_pair(self):
        def row(x,y):
            return dict(sft_greedy=dict(calls=[0],correct=x),grpo_greedy=dict(calls=[0,1],correct=y),
                        task=dict(group="digits",origin=0))
        rows = [row(False,True),row(True,False),row(False,True)]
        self.assertEqual(list(transitions(rows)),[dict(before=1,after=2,n=3,sft=1,grpo=2,win=2,loss=1)])
        groups = dict(subsets("fresh",rows))
        self.assertEqual(groups["human"],rows)
        self.assertEqual(groups["machine"],[])
        self.assertEqual(groups["grpo_multi"],rows)
