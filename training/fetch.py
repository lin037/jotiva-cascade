"""Fetch model inputs and public datasets."""
import argparse
import subprocess,tarfile
from paths import DATA_DIR, E5_DATA as E5, MDN, PURPOSE, STATIC
def get(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    tmp=path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','-fLsS','--retry','2','--max-time','900',url,'-o',str(tmp)],check=True)
    tmp.replace(path)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical", action="store_true", help="Also fetch MDN for the optional technical policy")
    parser.add_argument("--compact", action="store_true", help="Also fetch CLINC150 and T5 vocabulary for training")
    parser.add_argument("--news", action="store_true", help="Also fetch CLUE TNEWS validation for evaluation")
    args = parser.parse_args()
    base='https://huggingface.co/minishlab/potion-multilingual-128M/resolve/73908c3438cf03b6a01bcb9611d62b23d0726f08/'
    for f in ['model.safetensors','tokenizer.json']:get(base+f,STATIC/f)
    for f in ['train.csv','test.csv']:get('https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'+f,PURPOSE/f)
    langs=['en-US','fr-FR','de-DE','zh-CN']
    for l in langs:
        get('https://huggingface.co/datasets/PolyAI/minds14/resolve/40ce77cb32a384e4d50a568e1ec39ac804019d33/'+l+'/train-00000-of-00001.parquet',PURPOSE/(l+'.parquet'))
    get('https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz',E5/'massive.tgz')
    with tarfile.open(E5/'massive.tgz') as t:
        members={m.name.lstrip('./'):m for m in t.getmembers()}
        for l in langs:
            dest=E5/'1.1'/'data'/(l+'.jsonl');dest.parent.mkdir(parents=True,exist_ok=True)
            member=members['1.1/data/'+l+'.jsonl']
            dest.write_bytes(t.extractfile(member).read())
    if args.compact:
        from domains import CLINC_URL, T5_URL, clinc, t5_spellings
        get(CLINC_URL, DATA_DIR / 'clinc.json')
        clinc()  # Validate the pinned snapshot, including cached downloads.
        get(T5_URL, DATA_DIR / "t5-tokenizer.json")
        t5_spellings()
    if args.news:
        from benchmark import TNEWS_SHA256
        from hashlib import sha256
        path = DATA_DIR / "tnews.parquet"
        get("https://huggingface.co/datasets/clue/clue/resolve/main/tnews/validation-00000-of-00001.parquet", path)
        if sha256(path.read_bytes()).hexdigest() != TNEWS_SHA256:
            raise ValueError("Unexpected CLUE TNEWS validation snapshot")
    if args.technical:
        for repo,rev in [('content','9274067a31863bf4ce49bd8dc3a2623e1f3f7590'),('translated-content','27ad40bf29d2a34f92fb128ef38293da0f97b562')]:
            get(f'https://codeload.github.com/mdn/{repo}/tar.gz/{rev}',MDN/(repo+'.tgz'))


if __name__ == "__main__":
    main()
