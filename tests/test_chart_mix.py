import unittest
from PIL import Image
from zoomrl.mix_index import assign
from zoomrl.mix_tasks import ranked, region, rect_xy, parse_table, short, episode, ink
from zoomrl.mix_check import paired
from zoomrl.real import coverage

class MixTests(unittest.TestCase):
    def test_rank_must_be_unambiguous_on_both_sources(self):
        self.assertEqual(ranked([3,6,9,8],[30,60,90,80],"second highest"),3)
        self.assertEqual(ranked([3,6,9,8],[30,60,90,80],"lowest"),0)
        self.assertIsNone(ranked([3,6,9,9],[30,60,90,90],"highest"))
        self.assertIsNone(ranked([3,6,9,8],[30,60,78,80],"highest"))
        self.assertIsNone(ranked([1,2,3],[20,40,60],"second lowest"))

    def test_pixels_and_in_bounds_crops(self):
        im=Image.new("RGB",(800,557),"white")
        for r in ([0,0,23,14],[735,511,800,557],[110,140,620,475]):
            self.assertEqual(coverage(rect_xy(region(im,r),im),r),1)
        self.assertFalse(ink(im,[12,23,50,44]))
        im.paste("black",(19,26,35,31))
        self.assertTrue(ink(im,[12,23,50,44]))

    def test_match_csv_by_name_and_reject_duplicates(self):
        names,rows=parse_table(b"name,Female,Male\n2019,53%,47%\n2018,52%,48%\n")
        self.assertEqual(rows["2018"]["male"],48)
        self.assertIsNone(parse_table(b"row,one,ONE\nA,2,4\n"))
        self.assertIsNone(parse_table(b"row,one,two\nA,2,4\na,3,5\n"))
        self.assertTrue(short("Germany"))
        self.assertFalse(short("New York"))

    def test_prior_is_always_train(self):
        rows=[dict(source=str(i),prior=i<5,family="multi",native=True) for i in range(35)]
        assign(rows)
        self.assertTrue(all(t["split"]=="train" for t in rows[:5]))
        self.assertEqual(sum(t["split"]=="test" for t in rows),3)
        self.assertEqual(sum(t["split"]=="dev" for t in rows),3)
        self.assertEqual(assign([dict(r) for r in rows]),rows)

    def test_pair_needs_two_views_of_same_rank(self):
        def make(op,a,x):
            return dict(source="graph",**episode(op,"question",a,[([x,10,x+30,40],[0,1,2,3])],
                        pair="graph/rank",number="43",label="Tuscany"))
        left=make("rank_label","Tuscany",10)
        right=make("rank_value","43",700)
        self.assertEqual(paired([left,right]),1)
        with self.assertRaises(AssertionError):paired([left])
        with self.assertRaises(AssertionError):paired([left,make("rank_value","43",10)])
        with self.assertRaises(AssertionError):paired([left,make("rank_value","42",700)])
