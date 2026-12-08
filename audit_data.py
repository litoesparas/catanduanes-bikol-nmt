"""Audit the supplied frozen corpus without cleaning, resplitting or training."""
import csv,json,hashlib,re,unicodedata
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def key(text):
    text=''.join(c for c in unicodedata.normalize('NFD',text.lower()) if unicodedata.category(c)!='Mn')
    return ' '.join(re.sub(r'[^\w\s]',' ',text).split())
def audit():
    corpus=read(ROOT/'data/cleaned_parallel_corpus.csv')
    splits={x:read(ROOT/f'data/splits/{x}.csv') for x in ['train','val','test']}
    rows=[]
    for columns in [['english'],['southern','northern']]:
        sets={name:{key(row[c]) for row in records for c in columns if row[c]} for name,records in splits.items()}
        for a,b in [('train','val'),('train','test'),('val','test')]:rows.append({'columns':'+'.join(columns),'split_a':a,'split_b':b,'shared_sentences':len(sets[a]&sets[b])})
    if any(r['shared_sentences'] for r in rows):raise ValueError('Sentence leakage found')
    triple=lambda r:tuple(r[c] for c in ['english','southern','northern'])
    assert Counter(map(triple,corpus))==Counter(triple(r) for rs in splits.values() for r in rs)
    report={'corpus_rows':len(corpus),'complete_triples':sum(all(r[c] for c in ['english','southern','northern']) for r in corpus),'filled_southern_english_pairs':sum(bool(r['english'] and r['southern']) for r in corpus),'filled_northern_english_pairs':sum(bool(r['english'] and r['northern']) for r in corpus),'split_counts':{name:len(rs) for name,rs in splits.items()},'leakage':rows,'flagged_rows':len(read(ROOT/'data/flagged_rows_for_review.csv')),'files_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'data/cleaned_parallel_corpus.csv',*[ROOT/f'data/splits/{x}.csv' for x in splits]]},'minimum_1500_aligned_pairs_met':False,'corpus_changed':False}
    (ROOT/'results/data_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return report
if __name__=='__main__':audit()
