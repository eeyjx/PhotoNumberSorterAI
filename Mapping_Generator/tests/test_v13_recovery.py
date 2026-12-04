"""Offline regression tests: no network or production model downloads."""
import tempfile, unittest, threading, time
from pathlib import Path
from unittest.mock import patch
from PIL import Image, ImageDraw
from mapping_core import Row, rank
from engines import Engines,cpu_plan
from project import Project
from recognition_flow import recognize_rows
from table_geometry import recovery_crop

class RecoveryTests(unittest.TestCase):
    def test_short_requires_review(self):
        r=Row('x','p','004','test','front',1,'x.png')
        r.candidates=[dict(raw='170',score=.96,engine='RapidOCR')];rank(r,set())
        self.assertEqual(r.suggested,'170');self.assertIn('170',r.alternatives);self.assertTrue(r.warning)
        r.candidates.append(dict(raw='1701',score=.9,engine='RapidOCR',view='expanded'));rank(r,set())
        self.assertEqual(r.suggested,'1701');self.assertTrue(r.warning)
        self.assertEqual(r.status,'pending')
        r.candidates=[dict(raw='123',score=.96,engine='RapidOCR')];rank(r,{'123'});self.assertEqual(r.suggested,'123')
    def test_expanded_crop_contains_cross_boundary_stroke(self):
        im=Image.new('RGB',(300,140),'white');d=ImageDraw.Draw(im)
        d.rectangle((175,37,180,68),fill='black');d.rectangle((195,44,201,78),fill='black');d.rectangle((215,44,226,74),fill='black');d.rectangle((235,44,244,75),fill='black')
        crop=recovery_crop(im,(120,40,270,120),2,1,[40,80,120]);self.assertLess(crop.convert('L').getextrema()[0],128)
        self.assertGreaterEqual(crop.height,40)
    def test_worker_does_not_overwrite_manual_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            project=Project(tmp);p=project.file('cells/a.png');Image.new('RGB',(120,40),'white').save(p)
            r=Row('a','p','004','test','front',1,'cells/a.png');project.rows.append(r)
            entered=threading.Event();release=threading.Event()
            class Slow:
                def __init__(self,log):pass
                def recognize(self,images,*args):entered.set();release.wait(3);return [[dict(raw='9876',score=.99,engine='mock')]]
            th=threading.Thread(target=lambda:recognize_rows(project,[r],engine_factory=Slow,log=lambda s:None));th.start();self.assertTrue(entered.wait(3))
            with project.lock:r.value='1234';r.status='confirmed'
            release.set();th.join(5);self.assertFalse(th.is_alive());self.assertEqual(r.value,'1234');self.assertEqual(r.suggested,'')
    def test_cpu_budget(self):
        for n in (1,2,4,8,12,16,24,32):
            logical,budget,workers,threads=cpu_plan(n);self.assertLessEqual(workers*threads,budget);self.assertLessEqual(budget,logical)
            if n>=8:self.assertEqual(budget,n-2);self.assertGreater(workers,1)
    def test_parallel_sessions(self):
        e=Engines(log=lambda s:None);e.workers=3;e.ort_threads=1
        active=[];mutex=threading.Lock();peak=[0]
        def fake(child,im):
            with mutex:active.append(threading.get_ident());peak[0]=max(peak[0],len(active))
            time.sleep(.025)
            with mutex:active.pop()
            return [dict(raw='1234',score=.9,engine='mock')]
        try:
            with patch.object(Engines,'rapid_hand_line',fake):
                out=e.rapid_many([Image.new('RGB',(32,32)) for _ in range(18)])
            self.assertEqual(len(out),18);self.assertGreater(peak[0],1)
        finally:e.close()
