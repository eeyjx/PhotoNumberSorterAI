"""Run under Tk with a display (or xvfb-run); no real model required."""
import tempfile,threading,time
from unittest.mock import patch
from PIL import Image
from project import Project
from mapping_core import Row
from recognition_flow import recognize_rows
from app import App

def wait(app, condition, timeout=5):
    deadline=time.monotonic()+timeout
    while not condition() and time.monotonic()<deadline:
        app.update();time.sleep(.01)
    assert condition()

with tempfile.TemporaryDirectory() as td:
    a=App();a.project=Project(td);p=a.project
    page=dict(id='p',group='004',side='front',source='004front.jpg',image='pages/p.png',box=None,count=2,quality=.9,checked=False)
    p.pages.append(page);Image.new('RGB',(220,200),'white').save(p.file(page['image']))
    for k in range(2):
        name=f'cells/{k}.png';Image.new('RGB',(100,30),'white').save(p.file(name));p.rows.append(Row(str(k),'p','004','004front.jpg','front',k+1,name))
    a.refresh();started=threading.Event();release=threading.Event()
    class Mock:
        def __init__(self,log):pass
        def recognize(self,images,*args):started.set();release.wait(5);return [dicts() for _ in images]
    def dicts():return [dict(raw='1234',score=.98,engine='mock')]
    def wrapped(*args,**kw):return recognize_rows(*args,**kw,engine_factory=Mock)
    try:
        with patch('app.recognize_rows',side_effect=wrapped):
            a.run_ocr(p.rows);wait(a,lambda:started.is_set() and a.task_stage=='ocr')
            a.tree.selection_set('1');a.select_row();assert a.selected=='1'
            a.code_input.set('5678');a.refresh();assert a.code_input.get()=='5678'
            a.switch();a.update();assert a.code_input.get()=='5678'
            a.confirm_row();assert p.rows[1].status=='confirmed'
            release.set();wait(a,lambda:not a.busy)
            assert p.rows[1].value=='5678' and p.rows[1].suggested==''
            assert p.rows[0].suggested=='1234'
            print('GUI selection, refresh, language switch, edit and confirmation DURING OCR: PASS (mock engine)')
    finally:release.set();a.destroy()
