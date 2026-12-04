"""Offline workflow regression tests, using a mock recognizer, not AI accuracy tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from project import Project
from mapping_core import Row
from recognition_flow import import_and_recognize, recognize_rows, pending_unread, row_ocr_state


class FakeEngine:
    def __init__(self,log): pass
    def recognize(self,images,inventory,paddle,trocr):
        return [[dict(raw='D1000',score=.96,engine='mock')] for _ in images]


class NoCode(FakeEngine):
    def recognize(self,*args): return [[] for _ in args[0]]


class Broken(FakeEngine):
    def recognize(self,*args): raise RuntimeError('Model failed')


class TestAutoRecognition(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.project=Project(Path(self.tmp.name)/'project')
        self.image=Path(self.tmp.name)/'004正面.jpg'
        Image.new('RGB',(300,200),'white').save(self.image)
        self.logs=[];self.stages=[];self.progress=[]

    def do_import(self,auto=True,engine=FakeEngine,stop=lambda:False):
        # Mock only geometry, so the actual image import and project persistence run.
        with patch('project.propose_grid',return_value=((0,0,300,200),2,.9)),patch('project.refine_grid',return_value=None):
            import_and_recognize(self.project,self.image,auto=auto,engine_factory=engine,
                log=self.logs.append,stage=self.stages.append,stop=stop,
                progress=lambda n,t:self.progress.append((n,t)))

    def test_auto_and_persistence(self):
        self.do_import()
        self.assertEqual(self.stages,['import','ocr'])
        self.assertEqual(self.progress,[(2,2)])
        self.assertEqual([r.suggested for r in self.project.rows],['D1000','D1000'])
        self.assertTrue(all(r.status=='pending' for r in self.project.rows))
        self.assertFalse(pending_unread(self.project))
        self.assertEqual(Project.load(self.project.folder).rows[0].ocr_state,'done')

    def test_opt_out_and_resume_without_overwriting(self):
        self.do_import(auto=False)
        self.assertEqual(self.stages,['import'])
        r=self.project.rows[0];r.value='DI51';r.status='confirmed'
        self.assertEqual(len(pending_unread(self.project)),1)
        recognize_rows(self.project,self.project.rows,log=self.logs.append,engine_factory=FakeEngine)
        self.assertEqual((r.value,r.suggested,r.status),('DI51','','confirmed'))
        self.assertEqual(self.project.rows[1].suggested,'D1000')

    def test_no_code_vs_engine_failure(self):
        self.do_import(engine=NoCode)
        self.assertTrue(all(r.ocr_state=='done' and not r.suggested for r in self.project.rows))
        with self.assertRaisesRegex(RuntimeError,'Model failed'):
            recognize_rows(self.project,self.project.rows,log=self.logs.append,engine_factory=Broken,batch_size=1)
        self.assertEqual(self.project.rows[0].ocr_state,'error')
        self.assertEqual(self.project.rows[1].ocr_state,'done')
        self.assertIn('Model failed',Project.load(self.project.folder).rows[0].ocr_error)

    def test_cancel_does_not_launch_ocr(self):
        self.do_import(stop=lambda:bool(self.project.pages))
        self.assertEqual(self.stages,['import'])
        self.assertEqual(len(pending_unread(self.project)),2)

    def test_legacy_project_state(self):
        r=Row('x','p','004','test','front',1,'x.png')
        self.assertEqual(row_ocr_state(r),'new')
        r.evidence='no valid OCR candidate'
        self.assertEqual(row_ocr_state(r),'new')
        r.ocr_state='done'
        self.assertEqual(row_ocr_state(r),'done')

    def test_already_reviewed_rows_not_imported_again_into_ocr(self):
        self.do_import(auto=False)
        r=self.project.rows[0];r.value='0537';r.status='confirmed'
        self.do_import()
        self.assertEqual(r.value,'0537')
        self.assertEqual(self.project.rows[1].suggested,'')
        self.assertEqual([x.suggested for x in self.project.rows[2:]],['D1000','D1000'])

if __name__=='__main__':unittest.main()
