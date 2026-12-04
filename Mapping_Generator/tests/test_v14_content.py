"""Regression tests for identifier normalization and adaptive review routing."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image, ImageDraw
from mapping_core import code, ocr_code, rank, Row, export
from engines import Engines, candidate
from table_geometry import content_grid


class ReviewTests(unittest.TestCase):
    def test_normalize_machine_output_only(self):
        for raw,expected in [('DOI6','D016'),('DI51','D151'),('L5O7','1507'),('DIOOO','D1000'),('O537','0537'),('OIL','011'),('A12B34',''),('DSBZ','')]:
            self.assertEqual(ocr_code(raw),expected)
        self.assertEqual(code('DI51'),'DI51')
        self.assertEqual(ocr_code('OFF D016'),'')
        self.assertEqual(ocr_code('D10?'),'')
        row=Row('a','p','004','test','front',1,'a.png',candidates=[candidate('DOI6',.95,'Rapid'),candidate('D016',.91,'TrOCR')])
        rank(row,set());self.assertEqual(row.suggested,'D016')
        self.assertEqual(row.candidates[0]['raw'],'DOI6')
        self.assertIn('O/I/L normalized',row.evidence)
        self.assertEqual(row.status,'pending')
        row.value='DI51';row.status='confirmed';rank(row,set());self.assertEqual(row.value,'DI51')

    def test_correct_start_and_end(self):
        im=Image.new('RGB',(260,250),'white');d=ImageDraw.Draw(im)
        for y in (20,60,100,140,180,220):d.line((30,y,240,y),fill='black',width=1)
        # Synthetic prior starts on header row and misses the final code.
        for top in (60,100,140):
            for x in (135,154,174,194):d.rectangle((x,top+8,x+7,top+30),fill='black')
        with patch('table_geometry._requirement_horizontal_lines',return_value=([20,60,100,140,180,220],None,None)):
            bounds,audit=content_grid(im,(30,20,240,140),3,'back',[20,60,100,140])
        self.assertEqual(bounds,[60,100,140,180]);self.assertEqual(audit['status'],'adjusted')

    def test_variable_count_and_no_interior_deletion(self):
        im=Image.new('RGB',(260,300),'white');d=ImageDraw.Draw(im)
        for y in (20,60,100,140,180,220,260):d.line((30,y,240,y),fill='black',width=1)
        for top in (20,60,140,180):
            for x in (135,154,174,194):d.rectangle((x,top+8,x+7,top+30),fill='black')
        with patch('table_geometry._requirement_horizontal_lines',return_value=([20,60,100,140,180,220,260],None,None)):
            bounds,audit=content_grid(im,(30,20,240,180),4,'back',[20,60,100,140,180])
        self.assertEqual(bounds,[20,60,100,140,180,220]);self.assertIn(3,audit['weak_rows'])

    def test_engine_routing(self):
        im=Image.new('RGB',(120,40),'white')
        class Fake(Engines):
            def __init__(self, reads, trocr='D016'):
                super().__init__(lambda s:None);self.reads=iter(reads);self.t=0;self.p=0;self.tcode=trocr
            def rapid_hand_line(self,im):return next(self.reads)
            def trocr_batch(self,images):
                self.t+=len(images);return [[candidate(self.tcode,.94,'TrOCR')] for _ in images]
            def paddle_batch(self,images):
                self.p+=len(images);return [[candidate('D016',.95,'Paddle')] for _ in images]
        def rec(s,score=.91):return [candidate(s,score,'RapidOCR-EN')]
        with patch('engines.identifier_views',return_value=(im,im,True)):
            easy=Fake([rec('DOI6'),rec('D016')]);easy.recognize([im],set());self.assertEqual((easy.t,easy.p),(0,0))
            resolved=Fake([rec('D016'),rec('D018',.7)]);resolved.recognize([im],set());self.assertEqual((resolved.t,resolved.p),(1,0))
            difficult=Fake([rec('D018'),rec('D018',.65)]);difficult.recognize([im],set());self.assertEqual((difficult.t,difficult.p),(1,1))
            ponly=Fake([rec('D018'),rec('D018',.65)]);ponly.recognize([im],set(),use_trocr=False);self.assertEqual((ponly.t,ponly.p),(0,1))
            neither=Fake([rec('D018'),rec('D018',.65)]);neither.recognize([im],set(),use_paddle=False,use_trocr=False);self.assertEqual((neither.t,neither.p),(0,0))

if __name__=='__main__':unittest.main()
