"""Measure actual model inference on a saved project without changing its reviews.

The reference CSV is used ONLY after prediction. Use a separate inventory file
from actual photos if needed. Timing includes model loading but not page import.
"""
import argparse, copy, json, time, tempfile
from pathlib import Path
from project import Project
from mapping_core import evaluate, pairs_from_csv, inventory_from_csv
from recognition_flow import recognize_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',help='Path to project.json or its folder')
    p.add_argument('truth',help='Independent verified group,code CSV')
    p.add_argument('--rapid-only',action='store_true',help='Disable both heavy review engines')
    p.add_argument('--no-paddle',action='store_true',help='Disable Paddle automatic review')
    p.add_argument('--inventory',help='Separate photo candidate code CSV (optional)')
    p.add_argument('--group',action='append',help='Test selected groups, e.g. --group 004 --group 024')
    p.add_argument('--out',default='benchmark_v15.json')
    a=p.parse_args()
    project=Project.load(a.project);truth=pairs_from_csv(a.truth)
    rows=copy.deepcopy([r for r in project.rows if not a.group or r.group in a.group])
    if a.group:truth={pair for pair in truth if pair[0] in a.group}
    if not rows or not truth:raise ValueError('No selected rows or reference mappings')
    if a.inventory and Path(a.inventory).resolve()==Path(a.truth).resolve():raise ValueError('Do not use ground truth as inventory')
    scratch=tempfile.TemporaryDirectory(prefix="mapping_benchmark_")
    class Scratch:
        inventory=inventory_from_csv(a.inventory) if a.inventory else set()
        def page(self,pid):return project.page(pid)
        def file(self,path):
            if str(path).endswith('_rescue.png'):
                dest=Path(scratch.name)/Path(path).name
                return dest
            return project.file(path)
        def save(self):pass
    for r in rows:
        r.status='pending';r.value='';r.suggested='';r.candidates=[];r.alternatives=[];r.ocr_state='new';r.ocr_error=''
    t=time.perf_counter();recognize_rows(Scratch(),rows,use_trocr=not a.rapid_only,use_paddle=not (a.rapid_only or a.no_paddle))
    elapsed=time.perf_counter()-t;scratch.cleanup()
    result=evaluate(rows,truth);result.update(seconds=round(elapsed,2),rows=len(rows),rapid_only=a.rapid_only,inventory_used=bool(a.inventory))
    result['raw_rows']=[{'group':r.group,'source':r.source,'row':r.row,'suggested':r.suggested,'candidates':r.candidates,'state':r.ocr_state} for r in rows]
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('raw_rows','missing_suggested','extra_suggested')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
