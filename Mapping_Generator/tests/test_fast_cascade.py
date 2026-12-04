"""Test inference routing, not model recognition accuracy."""
import unittest
from unittest.mock import patch
from PIL import Image
from engines import Engines, candidate
from table_geometry import identifier_views

class Fake(Engines):
    def __init__(self, reads):
        super().__init__(lambda s:None);self.reads=iter(reads);self.rapid_count=0;self.heavy_count=0
    def rapid_hand_line(self, im):
        self.rapid_count+=1;return next(self.reads)
    def trocr_batch(self, images):
        self.heavy_count+=len(images);return [[candidate('D1000',.95,'TrOCR')] for _ in images]

class FastCascade(unittest.TestCase):
    def setUp(self):
        self.im=Image.new('RGB',(200,40),'white')
        self.addCleanup(patch.stopall)
        patch('engines.identifier_views',return_value=(self.im,self.im,True)).start()
    def test_exact_inventory_hit(self):
        e=Fake([[candidate('D1000',.97,'RapidOCR-EN')]])
        self.assertEqual(e.recognize([self.im],{'D1000'})[0][0]['raw'],'D1000')
        self.assertEqual((e.rapid_count,e.heavy_count),(1,0))
    def test_no_inventory_agreement(self):
        e=Fake([[candidate('DI51',.92,'RapidOCR-EN')]]*2)
        e.recognize([self.im],set());self.assertEqual((e.rapid_count,e.heavy_count),(2,0))
    def test_disagreement_one_rescue(self):
        e=Fake([[candidate('D1000',.92,'RapidOCR-EN')],[candidate('D100',.91,'RapidOCR-EN')]])
        result=e.recognize([self.im],set());self.assertEqual((e.rapid_count,e.heavy_count),(2,1))
        self.assertEqual(len(result[0]),3)
    def test_no_trocr_mode(self):
        e=Fake([[],[]]);e.recognize([self.im],set(),use_trocr=False);self.assertEqual(e.heavy_count,0)
    def test_empty_crop_not_detected(self):
        a,b,ok=identifier_views(self.im);self.assertFalse(ok);self.assertGreater(a.width,0)
