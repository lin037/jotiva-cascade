import csv,json,hashlib
from collections import defaultdict
from paths import PURPOSE as DATA, ROOT
LANGS=['en-US','zh-CN','fr-FR','de-DE']
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def bank():
    rows=defaultdict(list)
    for f in ['train.csv','test.csv']:
        for r in csv.DictReader((DATA/f).open(encoding="utf-8")):
            rows[r['category']].append(r['text'])
    keys=sorted(rows,key=sha)
    return rows,keys[32:],keys[16:32],keys[:16]
def bankset(keys):
    rows,*_=bank()
    names=[k.replace('_',' ').lower() for k in keys]
    return [('en-US',dict(note=s,folders=names),i) for i,k in enumerate(keys) for s in sorted(set(rows[k]),key=sha)[:60] if sum(c.isalnum() for c in s)>=20]
def mindsets():
    import pyarrow.parquet as pq
    desc={v[0]:v[1:] for l in (ROOT / 'minds.tsv').read_text(encoding="utf-8").splitlines() if (v:=l.split('\t'))}
    data=[];seen=set()
    for j,lang in enumerate(LANGS):
        schema=pq.read_schema(DATA/f'{lang}.parquet')
        keys=json.loads(schema.metadata[b'huggingface'])['info']['features']['intent_class']['names']
        names=[desc[k][j] for k in keys]
        for row in pq.read_table(DATA/f'{lang}.parquet',columns=['transcription','intent_class']).to_pylist():
            s=row['transcription'].strip()
            if sum(c.isalnum() for c in s)<20 or (lang,s) in seen:continue
            seen.add((lang,s));data.append((lang,dict(note=s,folders=names),row['intent_class']))
    return data
