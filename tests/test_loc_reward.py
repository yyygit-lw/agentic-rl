from copy import deepcopy
from unittest import TestCase

from zoomrl.loc_reward import WEIGHT, bonus, measure, price, mp
from zoomrl.loc_diagnostics import check_replay, credit, flips, outcomes, reprice, summarize_signals

GEO = dict(target=[145,245,155,255], size=[500,300], axis=0, index=1,
           spacing=50, centers=[100,150,200,250,300,350,400])
CENTER = [100,200,200,300]
SHIFTED = [140,200,240,300]
MISS = [201,200,301,300]


def sample(i,box,ok=True):
    return dict(id="p",draw=i,correct=ok,reason="answer",calls=[dict(rect=box)] if box else [],
                turns=[dict(generated=2)])


class TestLocate(TestCase):
    def test_bonus(self):
        r=sample(0,CENTER)
        for arm in ("B","C"):
            self.assertAlmostEqual(bonus(arm,GEO,r),WEIGHT)
            self.assertEqual(bonus(arm,None,r),0.)
            self.assertEqual(bonus(arm,GEO,sample(0,None)),0.)
            self.assertEqual(bonus(arm,GEO,dict(r,reason="truncated")),0.)
            self.assertLess(bonus(arm,GEO,sample(0,[0,0,500,300])),WEIGHT)
            self.assertEqual(bonus(arm,GEO,sample(0,MISS)),0.)
            twice=sample(0,MISS)
            twice["calls"]+=r["calls"]
            self.assertEqual(bonus(arm,GEO,twice),0.)
        self.assertEqual(bonus("A",GEO,r),0)
        self.assertEqual(bonus("B",GEO,sample(0,SHIFTED)),WEIGHT)
        self.assertLess(bonus("C",GEO,sample(0,SHIFTED)),WEIGHT)
        self.assertAlmostEqual(bonus("B",GEO,sample(0,[150,200,250,300])),WEIGHT*.5)

    def test_localization(self):
        self.assertTrue(measure(GEO,sample(0,CENTER))["hit"])
        self.assertFalse(measure(GEO,sample(0,SHIFTED))["hit"])
        self.assertFalse(measure(GEO,sample(0,[125,200,225,300]))["hit"])
        self.assertFalse(measure(GEO,sample(0,None))["hit"])

    def test_matched_control(self):
        rows=[sample(i,b,i%2==0) for i,b in enumerate((CENTER,None,MISS,SHIFTED))]
        expected=deepcopy(rows)
        mp.priced(expected)
        for arm in ("A","B","C"):
            actual=deepcopy(rows)
            items=[dict(sample_id="p")]
            if arm=="A":items[0]["geo"]=GEO
            price(arm,items,actual)
            for r in actual:self.assertEqual(r.pop("loc_bonus"),0)
            self.assertEqual(actual,expected)

    def test_only_center_separates(self):
        for arm in ("A","B","C"):
            group=[sample(i,b) for i,b in enumerate((CENTER,SHIFTED,CENTER,SHIFTED))]
            price(arm,[dict(sample_id="p",geo=GEO)],group)
            self.assertEqual(group[0]["adv"]>0,arm=="C")
            self.assertAlmostEqual(sum(r["adv"]for r in group),0.)

    def test_repricing_leaves_original_intact(self):
        items=[dict(sample_id="p",geo=GEO),dict(sample_id="q")]
        rows=[sample(i,b) for i,b in enumerate((CENTER,SHIFTED,CENTER,SHIFTED))]
        rows.extend(dict(sample(i,None),id="q") for i in range(4))
        price("A",items,rows)
        saved=deepcopy(rows)
        stats=summarize_signals("A",list(reprice(items,rows,"A")))
        self.assertEqual([r["active"] for r in stats],[0,0,1])
        self.assertEqual(stats[-1]["year_questions"],1)
        self.assertEqual(stats[-1]["extra_all_correct"],1)
        self.assertEqual(saved,rows)

    def test_full_and_hit_are_different(self):
        def evaluated(box,ok):
            return dict(measure(GEO,sample(0,box)),correct=ok)
        cases=[dict(geo=GEO,A=evaluated(SHIFTED,False),C=evaluated(CENTER,True)),
               dict(geo=GEO,A=evaluated(CENTER,True),C=evaluated(None,True))]
        self.assertEqual(outcomes(cases,"A","year")["covered_but_off"],1)
        self.assertEqual(outcomes(cases,"C","year")["miss_correct"],1)
        cells=flips(cases,"C","A","year")
        self.assertEqual([(r["hit_delta"],r["answer_delta"]) for r in cells if r["n"]],[(-1,0),(1,1)])

    def test_positive_credit_on_wrong_answers(self):
        rows=[sample(i,b,False) for i,b in enumerate((CENTER,MISS,CENTER,MISS))]
        base=deepcopy(rows)
        mp.priced(base)
        for arm in ("A","B","C"):
            price(arm,[dict(sample_id="p",geo=GEO)],rows)
            counts=credit(rows,base)
            self.assertEqual(counts["positive_wrong"],0 if arm=="A" else 2)
            self.assertEqual(counts["positive_wrong"],counts["wrong_positive_only_with_bonus"])
            self.assertEqual(counts["positive_wrong_sum"],counts["positive_sum"])

    def test_vertical_category_axis(self):
        geo=dict(GEO,axis=1,index=3)
        self.assertTrue(measure(geo,sample(0,SHIFTED))["hit"])
        for arm in ("B","C"):
            self.assertEqual(bonus(arm,geo,sample(0,SHIFTED,False)),WEIGHT)
        off=measure(geo,sample(0,[100,150,200,260]))
        self.assertTrue(off["full"])
        self.assertFalse(off["hit"])

    def test_replay_only_tolerates_score_roundoff(self):
        ref = dict(adv=.01,loc_bonus=.1,rect=[10,11,22,23])
        close = dict(ref,adv=.01+2e-17)
        check_replay([close],[ref],"C")
        with self.assertRaises(AssertionError):
            check_replay([close],[ref],"A")
        for change in (dict(adv=.0100001),dict(rect=[9,11,22,23])):
            with self.assertRaises(AssertionError):
                check_replay([dict(ref,**change)],[ref],"C")
        with self.assertRaises(AssertionError):
            check_replay([dict(adv=1e-17)],[dict(adv=0.)],"C")
