import tempfile
from project import Project
from recognition_flow import import_and_recognize
class MockEngine:
    def __init__(self,log):pass
    def recognize(self,images,*args):
        return [[dict(raw='D1000',score=.9,engine='MOCK')] for _ in images]
with tempfile.TemporaryDirectory() as tmp:
    p=Project(tmp);stages=[];progress=[]
    import_and_recognize(p,__import__('sys').argv[1],log=lambda s: print(s,flush=True) if ' #' not in s else None,stage=stages.append,progress=lambda n,t:progress.append((n,t)),engine_factory=MockEngine)
    q=Project.load(tmp)
    assert len(q.pages)==30 and len(q.rows)==555,(len(q.pages),len(q.rows))
    assert all(r.ocr_state=='done' and r.suggested=='D1000' and r.status=='pending' for r in q.rows)
    assert stages==['import','ocr'] and progress[-1]==(555,555)
    print('REAL INPUT + MOCK OCR: 30 pages, 555 rows, automatic dispatch and persistence PASS. NOT an accuracy measurement.')
