"""Fit the optional policy for technical reference headings."""
import json
import re
import tarfile

import numpy as np
from sklearn.linear_model import LogisticRegression

from features import enc, gate, pair_rows, un
from mdn_data import LANGS, corpus, examples
from paths import MDN, PACKED

def titles():
    result={}
    for f in ('content','translated-content'):
        with tarfile.open(MDN / f'{f}.tgz','r|gz') as t:
            for m in t:
                v=re.fullmatch(r'[^/]+/files/([^/]+)/web/api/([^/]+)/([^/]+)/index.md',m.name)
                if not v or v[1] not in LANGS or not m.isfile():continue
                raw=t.extractfile(m).read().decode();parts=raw.split('---',2)
                if len(parts)<3:continue
                title=re.search(r'(?m)^title:\s*(.+)$',parts[1])
                if title:result[v[2],v[1],v[3]]=title[1].strip().strip('"').strip("'")
    return result

def groups(doc, split, center, transform):
    rows=examples(doc, split)
    result=[]
    def dense(texts):return un((enc(texts)-center)@transform)
    for l in sorted({l for l,_,_ in rows}):
        rr=[(r,i) for lang,r,i in rows if lang==l]
        dirs=rr[0][0]['folders']
        notes=[r['note'] for r,i in rr]
        score=dense(notes)@dense(dirs).T
        exact=np.array([[bool(re.search(r'(?<![a-zA-Z0-9_])'+re.escape(k)+r'(?![a-zA-Z0-9_])',t,flags=re.I)) for k in split] for t in notes])
        result.append((l,np.stack([score,exact],axis=2),np.array([i for r,i in rr])))
    return result


def main():
    docs, split = corpus()
    page_titles = titles()
    titled = {
        key: {
            (language, child): (page_titles.get((key, language, child), "") + " " + text if child else text)
            for (language, child), text in pages.items()
        }
        for key, pages in docs.items()
    }
    center = np.fromfile(PACKED / "center.bin", "<f4")
    transform = np.fromfile(PACKED / "whiten.bin", "<f4").reshape(256, 256)
    training = groups(titled, split["train"][:24], center, transform)
    validation = groups(titled, split["val"], center, transform)
    x = np.vstack([features.reshape(-1, 2) for _, features, _ in training])
    y = np.concatenate([
        (np.arange(features.shape[1]) == labels[:, None]).ravel()
        for _, features, labels in training
    ])
    rank = LogisticRegression(class_weight="balanced").fit(x, y).coef_[0]
    weights, threshold = gate(pair_rows(validation, rank))
    policy = dict(rank=rank.tolist() + [0], gate=weights.tolist(), threshold=float(threshold))
    (PACKED / "tech-policy.json").write_text(json.dumps(policy))


if __name__ == "__main__":
    main()
