"""Read the pinned MDN reference pages used by the technical policy."""
import hashlib
from collections import defaultdict
import re
import tarfile

from paths import MDN

LANGS = ('en-us', 'zh-cn', 'ja', 'fr')

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def prose(raw):
    parts = raw.split('---',2)
    if len(parts)<3: return ''
    body = re.split(r'^##+ ',parts[2],maxsplit=1,flags=re.M)[0]
    body = re.sub(r'\{\{\s*\w+\(\s*"([^"]+)"[^{}]*\)\s*\}\}',r' \1 ',body,flags=re.I)
    body = re.sub(r'\{\{[^{}]*\}\}|\x60\x60\x60.*?\x60\x60\x60|<[^>]+>',' ',body,flags=re.S)
    body = re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',body)
    return ' '.join(body.replace('*','').replace(chr(96),'').split())[:600]

def corpus():
    docs = defaultdict(dict)
    for file in ('content','translated-content'):
        with tarfile.open(MDN / f'{file}.tgz','r|gz') as tar:
            for member in tar:
                m=re.fullmatch(r'[^/]+/files/([^/]+)/web/api/([^/]+)(?:/([^/]+))?/index.md',member.name)
                if not m or m[1] not in LANGS or not member.isfile():continue
                text=prose(tar.extractfile(member).read().decode())
                if len(text)>=25:
                    docs[m[2]][m[1],m[3] or '']=text
    groups=[k for k,v in docs.items() if all((lang,'') in v and sum(l==lang and bool(child) for l,child in v)>=3 for lang in LANGS)]
    groups.sort(key=digest)
    if len(groups)<54:raise ValueError(len(groups))
    return docs,{'train':groups[36:],'val':groups[18:36],'test':groups[:18]}

def examples(docs, groups):
    result=[]
    for lang in LANGS:
        for i,key in enumerate(groups):
            pages=sorted([(ch,t) for (l,ch),t in docs[key].items() if l==lang and ch],key=lambda p:digest(key+p[0]))[:8]
            for ch,text in pages:
                folders=[k+'：'+docs[k][lang,''][:240] for k in groups]
                result.append((lang,dict(note=text,folders=folders),i))
    return result
