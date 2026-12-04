import tempfile,time
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import app, recognition_flow
from project import Project
class FakeEngine:
    def __init__(self,log):pass
    def recognize(self,images,*args):return [[dict(raw='D1000',score=.98,engine='mock')] for i in images]
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'004正面.jpg';Image.new('RGB',(300,200),'white').save(p)
    a=app.App();a.project=Project(Path(tmp)/'project');a.refresh()
    original=app.import_and_recognize
    def wrapped(*args,**kwargs):return original(*args,**kwargs,engine_factory=FakeEngine)
    with patch('app.import_and_recognize',side_effect=wrapped),patch('project.propose_grid',return_value=((0,0,300,200),2,.9)),patch('project.refine_grid',return_value=None):
        a.import_path(str(p));deadline=time.monotonic()+15
        while a.busy and time.monotonic()<deadline:a.update();time.sleep(.02)
        assert not a.busy and not a.task_error
        assert len(a.project.rows)==2 and all(r.suggested=='D1000' for r in a.project.rows)
        assert 'AI候选 2' in a.ocr_stats.get(),a.ocr_stats.get()
        assert len(a.tree.get_children())==2
        a.switch();a.update();assert 'AI suggestions 2' in a.ocr_stats.get()
        print('GUI auto-import + OCR + bilingual stats: PASS (mock engine)')
        a.destroy()
