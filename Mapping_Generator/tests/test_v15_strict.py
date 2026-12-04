"""Strict-code and difficult-row routing tests; no downloaded models required."""
import csv, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image, ImageDraw
from mapping_core import (valid_identifier, ocr_code, rank, Row, conflict_locations,
                          conflict_peers, needs_review, export)
from engines import Engines, candidate
from recognition_flow import recognize_rows
from project import Project

class StrictTests(unittest.TestCase):
    def test_whole_code_validation(self):
        for raw,expected in [('D1000','D1000'),('0537','0537'),('123','123'),('DIOOO','D1000'),('０５３７','0537'),('D 1 O O O','D1000'),('DI51','D151'),('L5O7','1507'),('DD016',''),('D1B6',''),('1D67',''),('A123',''),('12S4',''),('D12X',''),('D1?6',''),('D016 / D017',''),('OFF D016','')]:
            self.assertEqual(ocr_code(raw),expected,raw)
        self.assertEqual(valid_identifier('DI51'),'')
        self.assertEqual(valid_identifier('D151'),'D151')

    def test_independent_votes_and_invalid_hypothesis(self):
        cs=[candidate('D1B6',.99,'RapidOCR-EN'),candidate('D016',.90,'RapidOCR'),candidate('D016',.89,'TrOCR')]
        self.assertTrue(needs_review(cs))
        cs.append(candidate('D016',.90,'Paddle'))
        self.assertFalse(needs_review(cs))
        row=Row('x','p','004','x.jpg','front',1,'a.png',candidates=cs)
        rank(row,set());self.assertEqual(row.suggested,'D016');self.assertNotIn('D1B6',row.alternatives)
        row.candidates=[candidate('D15',.90,'RapidOCR')];rank(row,set());self.assertEqual(row.suggested,'D15');self.assertTrue(row.warning)
        row.candidates=[candidate('D15B',.9,'RapidOCR')];rank(row,set());self.assertEqual(row.suggested,'');self.assertIn('Unresolved',row.warning)

    def test_paddle_called_on_invalid_and_empty(self):
        im=Image.new('RGB',(100,40),'white')
        class Fake(Engines):
            def __init__(self, raw):super().__init__(lambda s:None);self.raw=raw;self.p=0;self.t=0
            def rapid_hand_line(self,im):return [candidate(self.raw,.99,'RapidOCR-EN')] if self.raw else []
            def trocr_batch(self,ims):self.t+=len(ims);return [[candidate('D1X6',.98,'TrOCR')] for _ in ims]
            def paddle_batch(self,ims):self.p+=len(ims);return [[candidate('D016',.97,'Paddle')] for _ in ims]
        with patch('engines.identifier_views',return_value=(im,im,True)):
            for raw in ('D1B6',''):
                e=Fake(raw);res=e.recognize([im],set());self.assertEqual((e.t,e.p),(1,1));self.assertTrue(any(ocr_code(c['raw'])=='D016' for c in res[0]))
            e=Fake('');e.recognize([im],set(),use_paddle=False);self.assertEqual(e.p,0)

    def test_deep_review_and_constraint_cap_routing(self):
        im=Image.new('RGB',(120,40),'white')
        class Fake(Engines):
            def __init__(self):super().__init__(lambda s:None);self.p=0;self.t=0
            def paddle_batch(self,ims):self.p+=len(ims);return [[] for _ in ims]
            def trocr_batch(self,ims,constrained=False):self.t+=len(ims);assert constrained;return [[candidate('D1000',.74,'TrOCR-constrained')] for _ in ims]
        with patch('engines.identifier_views',return_value=(im,im,True)):
            e=Fake();rs=e.final_review([im],[[candidate('D1B00',.98,'RapidOCR')]],set());self.assertEqual((e.p,e.t),(1,1));self.assertEqual(rs[0][0]['raw'],'D1000')
            e=Fake();rs=e.final_review([im],[[]],set(),False,False);self.assertEqual((e.p,e.t),(0,0));self.assertEqual(rs,[[]])
        with patch('engines.identifier_views',return_value=(im,im,False)):
            e=Fake();e.final_review([im],[[]],set());self.assertEqual(e.t,0)

    def test_token_prefix_filter_multidigit_and_eos(self):
        class Tokenizer:
            all_special_ids=[0,1]
            vocab={'<s>':0,'</s>':1,'D':2,'10':3,'00':4,'X':5,'ĠD':6,'Ġ12':7,'4':8,'D12':9,'Ġ':10,'DD':11}
            def get_vocab(self):return self.vocab
            def decode(self,ids,**kw):
                inv={v:k for k,v in self.vocab.items()};return ''.join(inv[i].replace('Ġ',' ') for i in ids if i not in self.all_special_ids)
        class Ids(list):
            def tolist(self):return list(self)
        e=Engines(lambda s:None);e.processor=SimpleNamespace(tokenizer=Tokenizer());e.trocr=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=1))
        fn=e._identifier_prefix_filter();first=fn(0,Ids([0]));self.assertIn(2,first);self.assertIn(9,first);self.assertNotIn(5,first);self.assertNotIn(1,first)
        after=fn(0,Ids([0,2]));self.assertIn(3,after);self.assertNotIn(2,after);self.assertNotIn(7,after);self.assertNotIn(1,after)
        done=fn(0,Ids([0,2,3,4]));self.assertIn(1,done);self.assertNotIn(9,done)

    def test_conflict_rows_and_export(self):
        a=Row('a','p','009','009front.jpg','front',8,'a.png',value='1885',status='confirmed')
        b=Row('b','q','014','014back.jpg','back',13,'b.png',value='1885',status='confirmed')
        c=Row('c','q','014','014back.jpg','back',14,'c.png',suggested='1885')
        d=Row('d','q','014','014back.jpg','back',15,'d.png',suggested='1885',status='skipped')
        index=conflict_locations([a,b,c,d]);self.assertEqual([r.id for r in conflict_peers(a,index)],['b','c'])
        with tempfile.TemporaryDirectory() as tmp:
            n,bad=export(tmp,[a,b,c,d]);self.assertEqual(n,0);self.assertEqual(bad,{'1885':['009','014']})
            with open(Path(tmp)/'conflicts.csv',encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
            self.assertEqual({(r['source'],r['row']) for r in records},{('009front.jpg','8'),('014back.jpg','13')})
            a.value='DI51'
            with self.assertRaises(ValueError):export(tmp,[a,b])

    def test_deep_pass_after_crop_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Project(tmp);im=Image.new('RGB',(100,40),'white');im.save(p.file('cells/a.png'))
            r=Row('a','p','004','x.jpg','front',1,'cells/a.png',manual_crop=True);p.rows.append(r)
            class Fake:
                def __init__(self,log):pass
                def recognize(self,images,*args):return [[candidate('D1X6',.99,'RapidOCR')]]
                def final_review(self,images,candidates,inventory,use_paddle,use_trocr):return [[candidate('D016',.97,'Paddle')]]
            recognize_rows(p,[r],engine_factory=Fake,log=lambda s:None)
            self.assertEqual(r.suggested,'D016');self.assertEqual(r.status,'pending');self.assertEqual(Project.load(tmp).rows[0].suggested,'D016')

if __name__=='__main__':unittest.main()
