"""Replay positive, missing-folder and unrelated queries through an unmodified CLI."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import subprocess

from data import LANGS, ROOT, bank, sha
from domains import clinc, english, massive, notebooks, scenarios, split_clinc
from paths import BIN, DATA_DIR, MODEL, PROJECT, PURPOSE

TNEWS_SHA256 = "db0068274df1310edd3603003b8a51486dadb58a67e549304e8156f7dcc31aec"
NEWS = {
    "100": "故事", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经",
    "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事",
    "112": "旅游", "113": "国际", "114": "股票", "115": "农业", "116": "游戏",
}


def from_groups(groups, unknown=()):
    refs = [sorted(set(notes), key=sha)[:3] for notes in groups.values()]
    reserved = {text for group in refs for text in group}
    queries = [({"note": text}, i) for i, notes in enumerate(groups.values())
               for text in sorted(set(notes)) if text not in reserved]
    queries.extend(({"note": text}, None) for text in unknown if text not in reserved)
    return list(groups), refs, queries


def notes():
    obj = json.loads((PROJECT / "examples/short-notes.json").read_text(encoding="utf-8"))
    folders = obj["folders"]

    def request(value):
        if isinstance(value, str):
            return {"note": value}
        title, text = value
        return {"title": title, "note": text}

    queries = [(request(v), i) for i, item in enumerate(folders) for v in item["queries"]]
    queries.extend((request(v), None) for v in obj["reject"])
    return [x["description"] for x in folders], [x["examples"] for x in folders], queries


def field_notes():
    collections = defaultdict(list)
    with (PROJECT / "examples/field-notes.tsv").open(encoding="utf-8") as source:
        for profile, folder, *notes_ in csv.reader(source, delimiter="\t"):
            if len(notes_) != 7 or len(set(notes_)) != len(notes_):
                raise ValueError(f"Invalid field note row for {folder}")
            collections[profile].append((folder, notes_[:3], notes_[3:]))
    for profile, groups in collections.items():
        qs = [({"note": text}, i) for i, (_, _, items) in enumerate(groups) for text in items]
        yield profile, ([g[0] for g in groups], [g[1] for g in groups], qs)


def dated_notes():
    folders, refs, queries = notes()
    dated = []
    for i, (doc, label) in enumerate(queries):
        date = f"{2018 + i % 11}年{i % 12 + 1}月"
        text = "# " + date + "随记\n\n- [ ] " + doc["note"]
        dated.append((dict(doc, note=text), label))
    return folders, refs, dated


def minds(language, short=False, destination=None):
    import pyarrow.parquet as pq

    table = pq.read_table(PURPOSE / f"{language}.parquet", columns=["transcription", "intent_class"])
    keys = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent_class"]["names"]
    titles = {v[0]: v[1:] for line in (ROOT / "minds.tsv").read_text(encoding="utf-8").splitlines()
              if (v := line.split("\t"))}
    names = [titles[k][LANGS.index(destination or language)] for k in keys]
    groups = {k: [] for k in names}
    seen = set()
    short_queries = []
    for row in table.to_pylist():
        text = row["transcription"].strip()
        if text in seen:
            continue
        seen.add(text)
        n = sum(c.isalnum() for c in text)
        i = row["intent_class"]
        if n >= 20:
            groups[names[i]].append(text)
        elif n:
            short_queries.append(({"note": text}, i))
    folders, refs, queries = from_groups(groups)
    return folders, refs, short_queries if short else queries


def news():
    import pyarrow.parquet as pq

    path = DATA_DIR / "tnews.parquet"
    if sha256(path.read_bytes()).hexdigest() != TNEWS_SHA256:
        raise ValueError("Unexpected CLUE TNEWS validation snapshot")
    table = pq.read_table(path, columns=["sentence", "label"])
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    groups = {NEWS[k] + "：": [] for k in labels}
    # A query with multiple official labels would still have a valid destination
    # after deleting just one of them. Exclude these from both arms of the pair.
    unique = defaultdict(set)
    for row in table.to_pylist():
        unique[row["sentence"]].add(NEWS[labels[row["label"]]] + "：")
    for text, destinations in unique.items():
        if len(destinations) == 1:
            groups[next(iter(destinations))].append(text)
    return from_groups(groups)


def development_texts():
    seen = {text for split in english() for group in split for notes_ in group.values() for text in notes_}
    seen.update(text for library in notebooks() for notes_ in library.values() for text in notes_)
    for lang in LANGS:
        for partition in ("train", "dev"):
            seen.update(row["utt"] for row in massive(lang, partition))
    seen.update(text for text, _ in clinc()["oos_val"])
    return seen


def held_out():
    raw = clinc()
    seen = development_texts()
    groups = {key.replace("_", " "): [] for key in split_clinc()[2]}
    for text, name in raw["test"]:
        if name.replace("_", " ") in groups and text not in seen:
            groups[name.replace("_", " ")].append(text)
    yield "CLINC", from_groups(groups, [s for s, _ in raw["oos_test"] if s not in seen])
    rows, _, _, held = bank()
    yield "Banking", from_groups({key.replace("_", " "): rows[key] for key in held})
    yield "MASSIVE-zh", from_groups(scenarios("test"))


def scenarios_for(args):
    if "field" in args.suite:
        yield from field_notes()
        yield "dated", dated_notes()
    if "notes" in args.suite:
        folders, refs, qs = notes()
        yield "names", ([x.split("：")[0] + "：" for x in folders], refs, qs)
        yield "described", (folders, refs, qs)
    if "profiles" in args.suite:
        path = PROJECT / "examples/workspaces.json"
        for profile, groups in json.loads(path.read_text(encoding="utf-8")).items():
            qs = [({"note": text}, i) for i, (_, _, notes_) in enumerate(groups) for text in notes_]
            yield profile, ([g[0] for g in groups], [g[1] for g in groups], qs)
    if "minds" in args.suite:
        yield "zh-short", minds("zh-CN", short=True)
        yield "zh-en", minds("zh-CN", destination="en-US")
        for lang in LANGS:
            yield lang, minds(lang)
    if "held" in args.suite:
        yield from held_out()
    if "news" in args.suite:
        yield "TNEWS", news()


def requests(data, shots):
    folders, references, qs = data
    support = [group[:i % 4 if shots == "mixed" else int(shots)]
               for i, group in enumerate(references)]
    for doc, target in qs:
        yield dict(doc, folders=folders, support=support), target, "unknown" if target is None else "present"
        if target is not None:
            yield dict(doc, folders=folders[:target] + folders[target + 1:],
                       support=support[:target] + support[target + 1:]), None, "missing"


def by_folder(data):
    """Group queries by target without reducing the competing folder set."""
    folders, refs, qs = data
    groups = defaultdict(list)
    for doc, label in qs:
        if label is not None:
            groups[label].append((doc, label))
    for label, folder in enumerate(folders):
        if groups[label]:
            yield folder, (folders, refs, groups[label])


def replay(binary, model, cases, *, diagnose=False):
    totals = Counter(dict.fromkeys(
        ("present", "correct", "wrong", "abstain", "missing", "fp_missing", "unknown", "fp_unknown"), 0
    ))
    if diagnose:
        weights = json.loads((model / "policy.json").read_text(encoding="utf-8"))["rank"]
        totals.update(top1=0, blocked_correct=0)
    cases = iter(cases)
    while batch := list(islice(cases, 512)):
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _, _ in batch)
        result = subprocess.run([binary, "--model-dir", model], input=payload, stdout=subprocess.PIPE,
                                encoding="utf-8", check=True)
        if diagnose:
            payload = "".join(json.dumps(req, ensure_ascii=False) + "\n"
                              for req, label, _ in batch if label is not None)
            raw = subprocess.run([binary, "--model-dir", model, "metric-features"], input=payload,
                                 stdout=subprocess.PIPE, encoding="utf-8", check=True)
            vectors = iter(raw.stdout.splitlines())
        for (req, label, kind), line in zip(batch, result.stdout.splitlines(), strict=True):
            prediction = json.loads(line)
            if prediction is not None and (type(prediction) is not int or not 0 <= prediction < len(req["folders"])):
                raise ValueError(f"Invalid folder index {prediction}")
            if diagnose and label is not None:
                features = json.loads(next(vectors))
                scores = [sum(a * b for a, b in zip(weights, row, strict=True)) for row in features]
                first = max(range(len(scores)), key=scores.__getitem__)
                if prediction is not None and prediction != first:
                    raise ValueError("The reconstructed ranking differs from the classifier")
                totals["top1"] += first == label
                totals["blocked_correct"] += first == label and prediction is None
            totals[kind] += 1
            if label is None:
                totals["fp_" + kind] += prediction is not None
            elif prediction is None:
                totals["abstain"] += 1
            elif prediction == label:
                totals["correct"] += 1
            else:
                totals["wrong"] += 1
    total = totals["present"] + totals["missing"] + totals["unknown"]
    ok = totals["correct"] + totals["missing"] + totals["unknown"] - totals["fp_missing"] - totals["fp_unknown"]
    return dict(totals, accuracy=round(ok / total, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--binary", type=Path, default=BIN)
    parser.add_argument("--diagnose", action="store_true",
                        help="Also count correctly ranked positives rejected by the confidence gate")
    parser.add_argument("--by-folder", action="store_true",
                        help="Report paired queries for each target folder separately, excluding unrelated inputs")
    parser.add_argument("--suite", nargs="+", choices=["notes", "profiles", "field", "minds", "held", "news"],
                        default=["notes"])
    parser.add_argument("--shots", nargs="+", choices=["0", "1", "2", "3", "mixed"],
                        default=["0", "1", "2", "3", "mixed"])
    args = parser.parse_args()
    for key, data in scenarios_for(args):
        subsets = by_folder(data) if args.by_folder else [(None, data)]
        for folder, subset in subsets:
            for shots in args.shots:
                report = replay(args.binary, args.model_dir, requests(subset, shots), diagnose=args.diagnose)
                if folder is not None:
                    report["folder"] = folder
                print(json.dumps(dict(dataset=key, shots=shots, **report), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
