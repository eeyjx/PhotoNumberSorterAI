"""Persistent project store. Original requirements and photos are never modified."""
from __future__ import annotations
import json, uuid, traceback, threading
from pathlib import Path
from dataclasses import asdict
from mapping_core import Row, sources, identify, read_image, decode_name, rank, valid_identifier
from table_geometry import prepare_page, propose_grid, split_grid, refine_grid, split_measured_grid, content_grid
from PIL import Image


class Project:
    def __init__(self, folder):
        self.folder=Path(folder).resolve();self.folder.mkdir(parents=True,exist_ok=True)
        self.pages=[];self.rows=[];self.inventory=set();self.photo_audit=[];self.lock=threading.RLock()
        (self.folder/'pages').mkdir(exist_ok=True);(self.folder/'cells').mkdir(exist_ok=True)

    def file(self,relative): return self.folder/relative

    def save(self):
        with self.lock:
            dest=self.folder/'project.json'; tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps({'version':1,'pages':self.pages,'rows':[asdict(r) for r in self.rows],'inventory':sorted(self.inventory),'photo_audit':self.photo_audit},ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(dest)

    @classmethod
    def load(cls,path):
        p=Path(path);p=p/'project.json' if p.is_dir() else p
        d=json.loads(p.read_text(encoding='utf8')); obj=cls(p.parent)
        obj.pages=d['pages'];obj.rows=[Row(**r) for r in d['rows']];obj.inventory=set(d.get('inventory',[]));obj.photo_audit=d.get('photo_audit',[])
        # Migrate only machine suggestions. Preserve historical human decisions.
        for r in obj.rows:
            if r.status=='pending' and r.candidates:rank(r,obj.inventory)
            elif r.status=='pending' and r.suggested and not valid_identifier(r.suggested):
                r.suggested='';r.ocr_state='new'
        return obj

    def page(self, pid): return next(p for p in self.pages if p['id']==pid)

    def import_pages(self, path, log, stop):
        for i,(name,ref) in enumerate(sources(path),1):
            if stop(): break
            g,side=identify(name);pid=uuid.uuid4().hex[:12];name=decode_name(name)
            try:
                im=prepare_page(read_image(ref)); box,n,q=propose_grid(im,side)
                rel=f'pages/{pid}.png';im.save(self.file(rel),compress_level=1)
                p=dict(id=pid,group=g,side=side,source=name,image=rel,box=None,count=0,quality=q,checked=False)
                self.pages.append(p)
                if box:
                    bounds=refine_grid(im,box,n)
                    bounds,audit=content_grid(im,box,n,side,bounds)
                    if bounds:
                        box=(box[0],bounds[0],box[2],bounds[-1]);n=len(bounds)-1
                    self.set_grid(pid,box,n,g,side,bounds)
                    p['grid_audit']=audit
                    if audit['status']=='adjusted':
                        log(f'Grid corrected: {name} | {audit["prior_count"]} -> {n} rows | {audit["old_boundaries"][0]}:{audit["old_boundaries"][-1]} -> {bounds[0]}:{bounds[-1]}')
                    if audit.get('weak_rows'):
                        log(f'Grid review recommended: {name}, weak ink rows {audit["weak_rows"]}')
                log(f'{i}: {name} — {n} proposed rows, grid={q:.2f}')
            except Exception as ex:
                # Preserve the traceback for diagnosing library compatibility failures.
                log(f'Page import failed: {name}: {type(ex).__name__}: {ex}\n{traceback.format_exc()}')
            self.save()

    def set_grid(self,pid,box,n,group,side,boundaries=None):
        p=self.page(pid)
        with Image.open(self.file(p['image'])) as im: crops=split_measured_grid(im,box,n,boundaries)
        fresh=[]
        for i,im in enumerate(crops,1):
            rid=uuid.uuid4().hex[:12];rel=f'cells/{rid}.png';im.save(self.file(rel),compress_level=1)
            fresh.append(Row(rid,pid,group,p['source'],side,i,rel))
        self.rows=[r for r in self.rows if r.page_id!=pid]+fresh
        p.update(box=list(box),count=n,group=group,side=side,checked=False,boundaries=boundaries); self.save()

    def add_crop(self,pid,box,replace=None):
        p=self.page(pid)
        with Image.open(self.file(p['image'])) as im: crop=split_grid(im,box,1)[0]
        if replace:
            r=next(r for r in self.rows if r.id==replace)
            crop.save(self.file(r.crop));r.candidates=[];r.suggested='';r.alternatives=[];r.evidence='';r.value='';r.status='pending';r.ocr_state='new';r.ocr_error='';r.rescue_crop='';r.warning='';r.manual_crop=True
        else:
            rid=uuid.uuid4().hex[:12];rel=f'cells/{rid}.png';crop.save(self.file(rel))
            n=max((r.row for r in self.rows if r.page_id==pid),default=0)+1
            self.rows.append(Row(rid,pid,p['group'],p['source'],p['side'],n,rel,manual_crop=True))
        p['checked']=False; self.save()

    def rerank(self):
        for r in self.rows: rank(r,self.inventory)
        self.save()
