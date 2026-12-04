"""Offline regression tests; no model downloads or external data required."""
import csv, tempfile, unittest, zipfile
from pathlib import Path
from PIL import Image, ImageDraw
from mapping_core import *
from project import Project
from table_geometry import split_grid, variants
from engines import Engines

class TestCore(unittest.TestCase):
    def test_identifiers(self):
        for s in ('D1000','DI51','0537','A12B34','123456'):
            self.assertEqual(code(s),s)
        self.assertEqual(code('D 10 00'),'D1000')
        self.assertEqual(code('OFF D016'),'')
        self.assertEqual(code('D01?'),'')
        self.assertEqual(code('12345678901234567'),'')
        self.assertEqual(identify('要求/004#U53cd#U9762.jpg'),('004','back'))
        self.assertEqual(identify('009/front.jpg'),('009','front'))

    def test_rank_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Row('a','p','004','test','front',1,'a.png',candidates=[dict(raw='D076',score=.79,engine='TrOCR'),dict(raw='D016',score=.75,engine='RapidOCR')])
            rank(r,{'D016'});self.assertEqual(r.suggested,'D016');self.assertEqual(r.status,'pending');self.assertEqual(r.value,'')
            r.status='confirmed';r.value='D1000'
            r2=Row('b','p','009','test','front',2,'b.png',value='1885',status='confirmed')
            r3=Row('c','p','014','test','front',3,'c.png',value='1885',status='confirmed')
            r4=Row('d','p','024','test','front',4,'d.png',value='0537',status='confirmed')
            r5=Row('e','p','024','test','front',5,'e.png',suggested='DI51')
            n,bad=export(tmp,[r,r2,r3,r4,r5]);self.assertEqual(n,2);self.assertEqual(bad,{'1885':['009','014']})
            self.assertEqual(pairs_from_csv(Path(tmp)/'编号映射.csv'),{('004','D1000'),('024','0537')})
            self.assertEqual(evaluate([r],{('004','D1000')})['confirmed']['correct'],1)

    def test_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Project(tmp);im=Image.new('RGB',(200,100),'white');im.save(p.file('pages/test.png'))
            p.pages.append(dict(id='p',group='004',side='front',source='004front.jpg',image='pages/test.png',box=None,count=0,quality=0,checked=False))
            p.set_grid('p',(10,10,190,90),4,'004','front');self.assertEqual(len(p.rows),4)
            self.assertEqual(len(variants(Image.open(p.file(p.rows[0].crop)))),2)
            p.rows[0].status='confirmed';p.rows[0].value='DI51';p.save()
            q=Project.load(tmp);self.assertEqual(q.rows[0].value,'DI51')
            q.add_crop('p',(20,20,80,40),q.rows[0].id);self.assertEqual(q.rows[0].status,'pending')
            q.add_crop('p',(20,20,80,40));self.assertEqual(len(q.rows),5)
            with self.assertRaises(ValueError):split_grid(im,(10,10,2,3),2)

    def test_ocr_mock(self):
        class Fake(Engines):
            def trocr_batch(self,images):return [[dict(raw='D1000',score=.94,engine='TrOCR')] for _ in images]
            def rapid_hand_line(self,im):return [dict(raw='D1000',score=.95,engine='RapidOCR')]
        result=Fake().recognize([Image.new('RGB',(100,40),'white')],{'D1000'})
        self.assertEqual(len(result),1);self.assertGreaterEqual(len(result[0]),1)

if __name__=='__main__':unittest.main()
