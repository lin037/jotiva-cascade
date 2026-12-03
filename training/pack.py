import json,struct
import numpy as np
from tokenizers import Tokenizer
from collections import Counter
from paths import E5_DATA, PACKED, STATIC as DATA
def hash64(s):
    h=14695981039346656037
    for c in s:h=((h^ord(c))*1099511628211)&0xffffffffffffffff
    return h
def main():
    v=json.load(open(DATA/'tokenizer.json'))['model']['vocab']
    tok=Tokenizer.from_file(str(DATA/'tokenizer.json'))
    seen=Counter()
    for lang in ('zh-CN','en-US','de-DE','fr-FR'):
        rows=[r['utt'] for line in (E5_DATA / '1.1/data' / f'{lang}.jsonl').open() if (r:=json.loads(line))['partition']=='train']
        for r in tok.encode_batch(rows):seen.update(r.ids)
    # Keep train-attested vocabulary plus usable high-frequency Latin/CJK pieces.
    def useful(t):
        return all(ord(c)<0x0250 or 0x3400<=ord(c)<=0x9fff or c=='▁' for c in t)
    cand=[i for i,(t,_) in enumerate(v) if i>1 and 0<len(t)<=24 and (i in seen or useful(t))]
    cand.sort(key=lambda i:(i not in seen,len(v[i][0])!=1,-v[i][1],i))
    chosen=cand[:100000]
    with open(DATA/'model.safetensors','rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
    a=header['embeddings']
    mat=np.memmap(DATA/'model.safetensors',dtype='<f4',mode='r',offset=8+n+a['data_offsets'][0],shape=tuple(a['shape']))
    assert mat.shape==(len(v),256)
    hashes=set()
    PACKED.mkdir(exist_ok=True)
    with (PACKED / 'lex.bin').open('wb') as f:
        for i in chosen:
            s,score=v[i];h=hash64(s)
            assert h not in hashes;hashes.add(h)
            row=mat[i];scale=max(np.max(np.abs(row))/127,1e-12)
            f.write(struct.pack('<Qff',h,score,scale));f.write(np.rint(row/scale).clip(-127,127).astype('i1').tobytes())
    prefix={}
    for pos,i in enumerate(chosen):
        s=v[i][0]
        for n in range(1,len(s)):prefix.setdefault(hash64(s[:n]),0)
        prefix[hash64(s)]=pos+1
    slots=1<<(2*len(prefix)).bit_length()
    keys=np.zeros(slots,dtype='<u8');values=np.zeros(slots,dtype='<u4')
    for h,token in prefix.items():
        assert h
        k=h%(slots)
        while keys[k]:k=(k+1)%slots
        keys[k]=h;values[k]=token
    keys.tofile(PACKED / 'prefix.bin');values.tofile(PACKED / 'ids.bin')
    print('vocab',len(chosen),'train observed',len(seen))
if __name__=='__main__':main()
