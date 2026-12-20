"""Tiny synthetic checks. No network, GPU or ChartQA download required."""
import tempfile,unittest
from pathlib import Path
from PIL import Image
from zoomrl.sft_points import numeric,table_rows,distant,nearby,view,rect_xy
from zoomrl.sft_build import partition,Guard,pair_text
from zoomrl.sft_io import make_record,load_messages,safe,targets
from zoomrl import real

def point(x,y,v):
    return dict(index=x,label=str(x),ink=[x,y-18,x+20,y-5],bar=[x,y,20,v*3],
                value=v,percent=False,vertical=True)

class FakeTokenizer:
    def encode(self,text,add_special_tokens=False):return [7,8]
    def convert_tokens_to_ids(self,text):return 9
    def decode(self,ids,skip_special_tokens=False):return "".join(map(str,ids))

class TestDemonstrations(unittest.TestCase):
    def test_csv_order_and_ambiguous(self):
        raw=b"year,num\n2012,8\n2011,7\n2013,3\n2013,3\n"
        self.assertEqual(table_rows(raw),{"2011":7,"2012":8,"2013":None})
        self.assertEqual(numeric("3 250"),3250)
        self.assertEqual(numeric("4.0%"),4)
        for t in ["3.1%","-5","1,5","N/A","<|im_start|>"]:
            self.assertIsNone(numeric(t))

    def test_distinct_and_shared_views(self):
        im=Image.new("RGB",(800,480))
        p=point(60,225,25);q=point(640,180,40);r=point(110,204,32)
        self.assertTrue(distant(im,p,q))
        self.assertFalse(distant(im,p,r))
        self.assertIsNone(nearby(im,p,q))
        rect=rect_xy(nearby(im,p,r),im)
        self.assertTrue(all(real.coverage(rect,t["ink"])==1 for t in (p,r)))
        self.assertIn('"110"',pair_text(p,r,"sum",0))
        q["value"]=1
        self.assertFalse(distant(im,p,q))

    def test_replay_and_corruption(self):
        im=Image.new("RGB",(800,480),"orange")
        p=point(60,225,25);q=point(640,180,40)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            t=dict(id="a",question=pair_text(p,q,"sum",0),answer="65",boxes=[view(im,p),view(im,q)])
            row=make_record(root,t,im)
            self.assertEqual(row,make_record(root,t,im,False))
            self.assertEqual(list(row),["id","tools","messages"])
            msgs=load_messages(row,root)
            self.assertEqual([m["role"] for m in msgs],["user","assistant","tool","assistant","tool","assistant"])
            self.assertEqual(msgs[-1]["content"],"65")
            path=root/row["messages"][2]["content"][0]["image"]
            im.save(path)
            with self.assertRaises(ValueError):load_messages(row,root)
            with self.assertRaises(ValueError):safe(root,"../oops")

    def test_exclusion_distance_and_split(self):
        g=Guard()
        g.add(dict(sha256="a",pixels="b",dhash256="0"))
        self.assertTrue(g.seen(dict(sha256="z",pixels="c",dhash256="f")))
        self.assertFalse(g.seen(dict(sha256="z",pixels="c",dhash256="1f")))
        items=[dict(source=str(i)) for i in range(100)]
        a=partition(items)
        self.assertEqual(a,partition(items[::-1]))
        self.assertEqual([list(a.values()).count(s) for s in ("train","dev","test")],[90,5,5])

    def test_mask_assistant_and_eos(self):
        tok=FakeTokenizer()
        msgs=[dict(role="user",content="input"),dict(role="assistant",content="32")]
        labels,lengths=targets([7,1,9,7,8,3,2,9,0],tok,msgs)
        self.assertEqual(labels,[-100]*5+[3,2,9,-100])
        self.assertEqual(lengths,[3])
        with self.assertRaises(ValueError):targets([7,8,3,9],tok,msgs)
