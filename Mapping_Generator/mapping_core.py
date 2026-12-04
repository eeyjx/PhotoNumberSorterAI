"""Source-preserving mapping, review records, and candidate ranking. No OCR model imports."""
from __future__ import annotations
import csv, json, re, unicodedata, zipfile, io
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from functools import lru_cache
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps

EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff','.heic','.heif'}
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError: pass


def decode_name(s):
    return re.sub(r'#U([0-9a-fA-F]{4})',lambda m:chr(int(m[1],16)),s)


def identify(name):
    """Use a numeric filename prefix or nearest numeric parent, never OCR the group."""
    p=PurePosixPath(decode_name(name.replace('\\','/')))
    m=re.match(r'^(\d{3})(?!\d)',p.stem)
    group=m[1] if m else next((s for s in reversed(p.parts[:-1]) if re.fullmatch(r'\d{3}',s)), '')
    s=p.stem.lower()
    side='front' if '正面' in s or 'front' in s else 'back' if '反面' in s or 'back' in s else 'unknown'
    return group,side


def sources(path):
    p=Path(path)
    if p.is_dir():
        return [(str(x.relative_to(p).as_posix()),x) for x in sorted(p.rglob('*')) if x.is_file() and x.suffix.lower() in EXT]
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            return [(n,(p,n)) for n in sorted(z.namelist()) if PurePosixPath(n).suffix.lower() in EXT and not n.startswith('__MACOSX/')]
    if p.is_file() and p.suffix.lower() in EXT: return [(p.name,p)]
    raise ValueError('Select a folder, ZIP, or image file')


def read_image(ref):
    if isinstance(ref,tuple):
        with zipfile.ZipFile(ref[0]) as z:
            with z.open(ref[1]) as f, Image.open(io.BytesIO(f.read())) as im:
                return ImageOps.exif_transpose(im).convert('RGB')
    with Image.open(ref) as im: return ImageOps.exif_transpose(im).convert('RGB')


def code(raw):
    """Accept a complete code, not substrings or silently deleted punctuation."""
    t=unicodedata.normalize('NFKC',str(raw)).strip().upper()
    # Merge only spaces inside a code; reject phrases containing unrelated text.
    if ' ' in t:
        runs=t.split()
        if not (all(x.isdigit() for x in runs) or all(len(x)==1 for x in runs) or (len(runs[0])==1 and runs[0].isalpha() and all(x.isdigit() for x in runs[1:]))): return ''
        t=''.join(runs)
    return t if re.fullmatch(r'[A-Z0-9]{2,16}',t) and any(c.isdigit() for c in t) else ''


def valid_identifier(raw):
    """Strict current business rule; retain historical CSV reader separately."""
    t=unicodedata.normalize('NFKC',str(raw)).strip().upper()
    return t if 2<=len(t)<=16 and re.fullmatch(r'D?[0-9]+',t) else ''


def ocr_code(raw):
    """Normalize the three authorized ambiguous glyphs, then validate the whole code.

    Do not delete unknown letters, take substrings or guess missing digits.
    """
    t=unicodedata.normalize('NFKC',str(raw)).strip().upper()
    t=t.translate(str.maketrans('OIL','011'))
    if any(c.isspace() for c in t):
        # Spaces inside a single identifier are common OCR artifacts.
        t=''.join(t.split())
    return valid_identifier(t)


def engine_family(name):
    """Alternate views and constrained beams are not independent engines."""
    n=name.lower()
    if n.startswith('rapid'):return 'RapidOCR'
    if n.startswith('trocr'):return 'TrOCR'
    if n.startswith('paddle'):return 'Paddle'
    return name


def primary_readings(candidates):
    """Use the top *raw* hypothesis from each engine family as its vote.

    An invalid best reading must not become a high-confidence valid vote by
    silently selecting a lower-ranked beam.
    """
    best={}
    for c in candidates:
        family=engine_family(c['engine'])
        if family not in best or float(c['score'])>float(best[family]['score']):best[family]=c
    return best


def needs_review(candidates, inventory=()):
    """Gate expensive review on full-code validity, confidence and disagreement."""
    inventory=set(inventory)
    votes=defaultdict(int)
    for c in primary_readings(candidates).values():
        k=ocr_code(c['raw'])
        if k and (len(k)>=4 or k in inventory) and float(c['score'])>=.85:votes[k]+=1
    return not (len(votes)==1 and max(votes.values(),default=0)>=2 and
                (not inventory or next(iter(votes)) in inventory))

def group_code(raw):
    t=str(raw).strip()
    return t.zfill(3) if t.isascii() and t.isdigit() and len(t)<=3 else ''


def read_csv(path):
    for enc in ('utf-8-sig','gb18030'):
        try:
            with open(path,encoding=enc,newline='') as f: return list(csv.DictReader(f))
        except UnicodeDecodeError: continue
    raise ValueError('Cannot decode CSV')


def pairs_from_csv(path):
    records=read_csv(path); out=set()
    for r in records:
        if str(r.get('enabled','Y')).upper() in ('N','NO','0','FALSE'): continue
        g,c=group_code(r.get('group','')),code(r.get('code',''))
        if g and c: out.add((g,c))
    if not out: raise ValueError('CSV needs valid group,code columns')
    return out


def inventory_from_csv(path):
    rows=read_csv(path); result=set()
    for r in rows:
        c=ocr_code(r.get('recognized_code') or r.get('code') or '')
        if c: result.add(c)
    if not result: raise ValueError('CSV needs code or recognized_code column')
    return result


def conflicts(pairs):
    index=defaultdict(set)
    for g,c in pairs: index[c].add(g)
    return {c:sorted(gs) for c,gs in index.items() if len(gs)>1}


def alias(s): return s.translate(str.maketrans('OIL','011'))


@lru_cache(maxsize=65536)
def distance(a,b):
    a,b=alias(a),alias(b); p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(q[-1]+1,p[j]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]


@dataclass
class Candidate:
    raw:str
    score:float
    engine:str


@dataclass
class Row:
    id:str
    page_id:str
    group:str
    source:str
    side:str
    row:int
    crop:str
    candidates:list[dict]=field(default_factory=list)
    suggested:str=''
    alternatives:list[str]=field(default_factory=list)
    evidence:str=''
    value:str=''
    status:str='pending'  # pending / confirmed / skipped
    ocr_state:str=''  # legacy / new / done / error; separate from manual review
    ocr_error:str=''
    rescue_crop:str=''  # Original-page recovery preview; never replace reviewed crop.
    warning:str=''
    manual_crop:bool=False


def rank(row, inventory):
    """Re-rank actual OCR hypotheses; nearby inventory codes are review suggestions only."""
    inventory={ocr_code(c) for c in inventory if ocr_code(c)}
    scores=defaultdict(dict)
    for c in row.candidates:
        k=ocr_code(c['raw']);family=engine_family(c['engine'])
        if k:scores[k][family]=max(scores[k].get(family,0),float(c['score']))
    # Distinguish primary votes from alternate beams or repeated views.
    primary_votes=defaultdict(int)
    best_by_engine={name:(ocr_code(c['raw']),float(c['score'])) for name,c in primary_readings(row.candidates).items()}
    for k,confidence in best_by_engine.values():
        if k and confidence>=.80:primary_votes[k]+=1
    short = [k for k in scores if len(k)<4 and k not in inventory]
    full = [k for k in scores if k not in short]
    def subseq(a,b):
        it=iter(alias(b));return all(any(x==y for y in it) for x in alias(a))
    recovery={ocr_code(c['raw']) for c in row.candidates if c.get('view')=='expanded' and float(c['score'])>=.75}
    def score(k):
        value=max(scores[k].values())+.08*(len(scores[k])-1)+.16*max(0,primary_votes[k]-1)+(.10 if k in inventory else 0)
        if k in recovery and any(subseq(x,k) for x in short):value+=.08
        return value
    ranked=sorted(scores,key=lambda k:(primary_votes[k]>=2,score(k)),reverse=True)
    row.suggested=ranked[0] if ranked else ''
    row.warning=''
    if row.suggested in short:
        # Only promote a longer *observed* OCR hypothesis, never synthesize digits.
        best_full=max((k for k in full if k in recovery and any(subseq(x,k) for x in short)),key=score,default='')
        if best_full and (primary_votes[row.suggested]<2 or primary_votes[best_full]>=2) and score(best_full)>=score(row.suggested)-.12:
            row.suggested=best_full;row.warning='Recovered from overlapping row; verify against page'
        else:
            row.warning='Possible clipped/short code; verify original page'
    elif row.suggested in recovery and short:
        row.warning='Recovered from overlapping row; verify against page'
    if not row.suggested:row.warning='Unresolved: all available readings invalid or empty; manual entry required'
    near=[]
    for k in ranked[:3]:
        near.extend(sorted(c for c in inventory if c!=k and distance(k,c)<=1)[:8])
    row.alternatives=list(dict.fromkeys(([row.suggested] if row.suggested else [])+ranked+near))[:16]
    top=row.suggested
    row.evidence=('inventory exact' if top in inventory and top else 'not in inventory') if top else 'no reliable full-code candidate'
    if top: row.evidence+=f'; {len(scores[top])} engine(s)'
    if top and any(ocr_code(c['raw'])==top and code(c['raw'])!=top for c in row.candidates):
        row.evidence+='; O/I/L normalized to 0/1/1'
    if len({k for k,conf in best_by_engine.values() if k and conf>=.85})>1:
        row.evidence+='; conflicting model readings — verify'
        row.warning=(row.warning+'; ' if row.warning else '')+'Model disagreement'
    if row.suggested and not primary_votes[row.suggested]:
        row.warning=(row.warning+'; ' if row.warning else '')+'Low-confidence alternative'
    if row.suggested and max(scores[row.suggested].values())<.85:
        row.warning=(row.warning+'; ' if row.warning else '')+'Low OCR score'
    if any(c['raw'] and not ocr_code(c['raw']) for c in row.candidates):
        row.evidence+='; invalid raw reading(s) rejected'
    if row.warning:row.evidence+='; '+row.warning
    # Suggestions never set confirmation or replace a reviewed value.
    return row


def conflict_locations(rows, confirmed_only=False):
    """Index actual rows, not just group names. Same-group duplicates are warnings."""
    index=defaultdict(list)
    for r in rows:
        if r.status=='skipped' or (confirmed_only and r.status!='confirmed'):continue
        k=ocr_code(r.value if r.status=='confirmed' else r.suggested)
        if k and r.group:index[k].append(r)
    return {k:rs for k,rs in index.items() if len(rs)>1}


def conflict_peers(row, index):
    k=ocr_code(row.value if row.status=='confirmed' else row.suggested)
    return [r for r in index.get(k,[]) if r.id!=row.id] if row.status!='skipped' else []


def write_csv(path, columns, records):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore'); writer.writeheader();writer.writerows(records)


def evaluate(rows, truth):
    predicted={(r.group,r.suggested) for r in rows if r.suggested and r.group}
    confirmed={(r.group,r.value) for r in rows if r.status=='confirmed' and r.group and r.value}
    def metrics(p):
        tp=len(p & truth)
        return dict(predicted=len(p),truth=len(truth),correct=tp,extra=len(p-truth),missing=len(truth-p),precision=tp/len(p) if p else 0.,recall=tp/len(truth) if truth else 0.)
    return {'suggested':metrics(predicted),'confirmed':metrics(confirmed),'missing_suggested':sorted(truth-predicted),'extra_suggested':sorted(predicted-truth)}


def export(folder, rows):
    """Only reviewed, non-conflicting entries become the sorter-compatible CSV."""
    rows=list(rows)
    invalid=[r for r in rows if r.status=='confirmed' and (not r.value or valid_identifier(r.value)!=r.value)]
    if invalid:raise ValueError(f'{len(invalid)} confirmed record(s) violate the current identifier rule; review before export')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    pairs={(r.group,r.value) for r in rows if r.status=='confirmed' and group_code(r.group) and valid_identifier(r.value)==r.value}
    bad=conflicts(pairs)
    safe=sorted((g,c) for g,c in pairs if c not in bad)
    write_csv(folder/'编号映射.csv',['group','code'],[dict(group=g,code=c) for g,c in safe])
    locations=conflict_locations(rows,confirmed_only=True)
    write_csv(folder/'conflicts.csv',['code','groups','group','source','side','row','id','kind'],[dict(code=c,groups=' / '.join(sorted({r.group for r in rs})),group=r.group,source=r.source,side=r.side,row=r.row,id=r.id,kind='cross_group' if c in bad else 'same_group_duplicate') for c,rs in sorted(locations.items()) for r in rs])
    write_csv(folder/'review_audit.csv',['id','group','source','side','row','status','value','suggested','alternatives','evidence','candidates','crop','ocr_state','ocr_error','rescue_crop','warning','manual_crop'],[dict(asdict(r),alternatives=' / '.join(r.alternatives),candidates=json.dumps(r.candidates,ensure_ascii=False)) for r in rows])
    return len(safe),bad
