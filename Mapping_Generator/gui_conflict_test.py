"""Headless Tk integration test for exact conflict navigation and unresolved UI."""
import tempfile
from tkinter import ttk, Toplevel
from PIL import Image
from app import App
from mapping_core import Row
from project import Project

def descendants(widget):
    for w in widget.winfo_children():
        yield w
        yield from descendants(w)

with tempfile.TemporaryDirectory() as tmp:
    a=App();p=Project(tmp);a.project=p
    for i,g in enumerate(('009','014','024')):
        pid=f'p{i}';src=f'{g}front.jpg';crop=f'cells/{i}.png'
        Image.new('RGB',(100,40),'white').save(p.file(crop))
        p.pages.append(dict(id=pid,group=g,side='front',source=src,image=crop,box=None,count=1,quality=.9,checked=False))
        p.rows.append(Row(str(i),pid,g,src,'front',1,crop,suggested='1885' if i<2 else '',ocr_state='done'))
    a.refresh();a.update()
    assert '014front.jpg #1' in a.tree.item('0','values')[-1]
    assert '待人工录入' in a.tree.item('2','values')
    a.show_conflicts();a.update()
    win=next(w for w in a.winfo_children() if isinstance(w,Toplevel));tree=next(w for w in descendants(win) if isinstance(w,ttk.Treeview))
    assert set(tree.get_children())=={'0','1'}
    tree.selection_set('1')
    button=next(w for w in descendants(win) if isinstance(w,ttk.Button) and w.cget('text')=='跳转到选中项');button.invoke();a.update()
    assert a.selected=='1' and '009front.jpg' in a.detail.get('1.0','end')
    # Empty dialog should also work after correcting a candidate.
    p.rows[1].suggested='1886';a.refresh();a.show_conflicts();a.update()
    win=next(w for w in a.winfo_children() if isinstance(w,Toplevel));tree=next(w for w in descendants(win) if isinstance(w,ttk.Treeview));assert not tree.get_children()
    a.destroy();print('Conflict detail navigation and unresolved-code display: PASS')
