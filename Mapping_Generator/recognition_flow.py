"""Background OCR job, cancellation, per-batch checkpoints and source-page rescue."""
from PIL import Image
from time import perf_counter
from mapping_core import rank, ocr_code as code, needs_review, primary_readings
from engines import Engines
from table_geometry import recovery_crop
from contextlib import nullcontext
from pathlib import Path
import cv2


def row_ocr_state(row):
    if row.ocr_state:return row.ocr_state
    return 'done' if row.suggested or row.candidates else 'new'


def pending_unread(project):
    return [r for r in project.rows if r.status=='pending' and row_ocr_state(r)=='new']


def recognize_rows(project, rows, use_paddle=True, use_trocr=True, *,
                   log=print, stop=lambda:False, progress=lambda n,t:None,
                   engine_factory=Engines, batch_size=16):
    """Only commit results for still-pending rows; reviewed values are immutable here."""
    rows=[r for r in rows if r.status=='pending'];total=len(rows)
    if not total:log('OCR: no pending rows selected.');return
    log(f'OCR started: {total} rows | TrOCR={use_trocr}, RapidOCR=True, Paddle={use_paddle}')
    started=perf_counter();engine=engine_factory(log)
    lock=getattr(project,'lock',nullcontext())
    processed=suggested=unreadable=errors=rescue_count=deep_count=0
    # Prevent OpenCV from launching another full-size native pool on each OCR worker.
    cv2.setNumThreads(1)
    try:
        for start in range(0,total,batch_size):
            if stop():break
            batch=rows[start:start+batch_size];valid=[];images=[]
            for r in batch:
                if r.status!='pending':continue
                try:
                    with Image.open(project.file(r.crop)) as im:images.append(im.convert('RGB'))
                    valid.append(r)
                except Exception as ex:
                    with lock:
                        if r.status=='pending':r.ocr_state='error';r.ocr_error=f'{type(ex).__name__}: {ex}'
                    errors+=1;log(f'Crop open failed: {r.source} #{r.row}: {ex}')
            if valid:
                try:
                    output=engine.recognize(images,project.inventory,use_paddle,use_trocr)
                    if len(output)!=len(valid):raise RuntimeError('OCR batch result count mismatch')
                except Exception as ex:
                    with lock:
                        for r in valid:
                            if r.status=='pending':r.ocr_state='error';r.ocr_error=f'{type(ex).__name__}: {ex}'
                    project.save();log('OCR stopped after an engine error. Unprocessed rows remain available for retry.');raise
                # Recover suspicious short, empty, or low-score readings from the original page.
                rec=[];recims=[];page_cache={}
                if hasattr(engine,'recover') and not stop():
                    for i,(r,candidates) in enumerate(zip(valid,output)):
                        best=max(candidates,key=lambda c:float(c['score']),default=None)
                        if r.status!='pending' or r.manual_crop:continue
                        if best and len(code(best['raw']))>=4 and float(best['score'])>=.85:continue
                        try:
                            p=project.page(r.page_id)
                            if not p.get('box') or not 1<=r.row<=p['count']:continue
                            if r.page_id not in page_cache:
                                with Image.open(project.file(p['image'])) as im:page_cache[r.page_id]=im.convert('RGB')
                            crop=recovery_crop(page_cache[r.page_id],p['box'],p['count'],r.row,p.get('boundaries'))
                            rel=f'cells/{r.id}_rescue.png';crop.save(project.file(rel),compress_level=1)
                            rec.append((i,rel));recims.append(crop)
                        except Exception as ex:log(f'Recovery crop failed: {r.source} #{r.row}: {ex}')
                    if recims:
                        try:
                            new=engine.recover(recims)
                            if len(new)!=len(rec):raise RuntimeError('Rescue result count mismatch')
                            for (i,rel),cs in zip(rec,new):
                                output[i]=list(output[i])+cs
                                with lock:
                                    if valid[i].status=='pending':valid[i].rescue_crop=rel
                            rescue_count+=len(rec)
                        except Exception as ex:log(f'Recovery OCR failed: {ex}')
                # The last pass uses the original-page rescue crop when available.
                # Re-run heavy inference only for low quality or conflicting rows.
                if hasattr(engine,'final_review') and not stop() and (use_paddle or use_trocr):
                    expanded={i:im for (i,_),im in zip(rec,recims)}
                    indices=[]
                    for i,(r,cs) in enumerate(zip(valid,output)):
                        if r.status!='pending':continue
                        # Easy rows already passed the fast gate: two consistent
                        # Rapid views (or one exact inventory hit) need no deep pass.
                        best=max(cs,key=lambda c:float(c['score']),default=None)
                        k=code(best['raw']) if best else ''
                        same=[c for c in cs if code(c['raw'])==k and c['score']>=.88]
                        easy=k and (len(k)>=4 or k in project.inventory) and (not project.inventory or k in project.inventory) and best['score']>=.88 and all(code(c['raw'])==k for c in cs if c['score']>=.85) and (len(same)>=2 or (k in project.inventory and best['score']>=.95))
                        if not easy and needs_review(cs,project.inventory):indices.append(i)
                    if indices:
                        extra=engine.final_review([expanded.get(i,images[i]) for i in indices],[output[i] for i in indices],project.inventory,use_paddle,use_trocr)
                        if len(extra)!=len(indices):raise RuntimeError('Deep OCR result count mismatch')
                        for i,cs in zip(indices,extra):
                            output[i]=list(output[i])+[dict(c,view='expanded' if i in expanded else c.get('view','deep')) for c in cs]
                        deep_count+=len(indices)
                with lock:
                    for r,candidates in zip(valid,output):
                        if r.status!='pending':continue
                        r.candidates=candidates;rank(r,project.inventory);r.ocr_state='done';r.ocr_error=''
                        suggested+=bool(r.suggested);unreadable+=not bool(r.suggested)
            processed+=len(batch);project.save();progress(processed,total)
            log(f'OCR {processed}/{total}: {suggested} suggestions, {unreadable} no full code, {errors} errors, {rescue_count} expanded retries; {deep_count} deep reviews.')
    finally:
        if hasattr(engine,'close'):engine.close()
    log(f'Elapsed OCR time: {perf_counter()-started:.2f} s')
    log(f'OCR {"stopped" if stop() else "finished"}: {processed}/{total}; {suggested} suggestions; {unreadable} no full code; {rescue_count} expanded retries; {deep_count} deep reviews.')
    if unreadable and not stop():log(f'REVIEW REQUIRED: {unreadable} rows have no valid candidate after available engines. No fabricated code; inspect original page and enter manually.')


def import_and_recognize(project, path, *, auto=True, use_paddle=True, use_trocr=True,
                         log=print, stop=lambda:False, stage=lambda name:None,
                         progress=lambda n,t:None, engine_factory=Engines, importer=None):
    before={r.id for r in project.rows};stage('import')
    if importer is None:project.import_pages(path,log,stop)
    else:importer()
    added=[r for r in pending_unread(project) if r.id not in before]
    log(f'Import complete: {len(added)} new pending crops.')
    if auto and added and not stop():
        stage('ocr');recognize_rows(project,added,use_paddle,use_trocr,log=log,stop=stop,progress=progress,engine_factory=engine_factory)
    elif auto and not added:log('No new crops to recognize. Inspect import log or adjust grid.')
