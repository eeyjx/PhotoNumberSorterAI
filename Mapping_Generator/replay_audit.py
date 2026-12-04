"""Re-rank saved OCR candidates without downloading models or changing projects."""
import argparse,json
from mapping_core import read_csv,pairs_from_csv,ocr_code,rank,Row

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit');p.add_argument('truth');a=p.parse_args()
    records=read_csv(a.audit);truth={(g,ocr_code(c)) for g,c in pairs_from_csv(a.truth) if ocr_code(c)}
    old={(r['group'],r['suggested']) for r in records if r['suggested']};normalized={(g,ocr_code(c)) for g,c in old if ocr_code(c)}
    rows=[]
    for r in records:
        row=Row(r['id'],'replay',r['group'],r['source'],r['side'],int(r['row']),r['crop'],candidates=json.loads(r['candidates']));rank(row,set());rows.append(row)
    new={(r.group,r.suggested) for r in rows if r.suggested}
    print(json.dumps({'rows':len(rows),'truth_normalized':len(truth),'raw_correct':len(old&truth),'normalization_only_correct':len(normalized&truth),'reranked_correct':len(new&truth),'unresolved':sum(not r.suggested for r in rows)},indent=2))
if __name__=='__main__':main()
