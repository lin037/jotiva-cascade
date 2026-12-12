"""Check how much the old classifier depends on note length, folder count and reference quality."""
import argparse
from collections import defaultdict
import csv
from itertools import chain
from pathlib import Path
from random import Random
import sys

from benchmark import field_notes, minds, notes, replay, requests
from paths import BIN, PROJECT


def bare(data):
    folders, refs, queries = data
    return [text.split("：")[0] for text in folders], refs, queries


def phrases(split):
    """Two- to five-character subjects with optional purpose text and three references."""
    groups = defaultdict(dict)
    path = PROJECT / "examples" / f"phrases-{split}.tsv"
    with path.open(encoding="utf-8") as stream:
        for name, folder, body, *context in csv.reader(stream, delimiter="\t"):
            docs = body.split()
            if (folder in groups[name] or not docs or any(not 2 <= len(s) <= 5 for s in docs)
                    or len(context) != (4 if split == "test" else 0)):
                raise ValueError(f"Invalid phrase row {name}/{folder}")
            title = folder + "：" + context[0] if context else folder
            groups[name][folder] = title, context[1:], docs
    for name, book in groups.items():
        titles, refs, inputs = zip(*book.values())
        queries = [({"note": item}, i) for i, docs in enumerate(inputs) for item in docs]
        texts = {q["note"] for q, _ in queries}
        if len(texts) != len(queries) or texts.intersection(chain.from_iterable(refs)):
            raise ValueError(f"Repeated query or reference leakage in {name}")
        yield name, (list(titles), list(refs), queries)


def candidates(data, count, trials=10):
    """Keep the true folder and sample distractors, or swap in an unrelated singleton."""
    folders, refs, queries = data
    for seed in range(trials):
        rng = Random(seed)
        for doc, target in queries:
            others = [i for i in range(len(folders)) if i != target]
            rng.shuffle(others)
            keep = sorted([target, *others[:count - 1]])
            if count == 1:
                yield dict(doc, folders=[folders[target]], support=[[]]), 0, "present"
                yield dict(doc, folders=[folders[others[0]]], support=[[]]), None, "missing"
            else:
                subset = [folders[i] for i in keep], [refs[i] for i in keep], [(doc, keep.index(target))]
                yield from requests(subset, "0")


def noisy(data, mode):
    for req, label, kind in requests(data, "3"):
        refs = req["support"]
        if mode == "duplicate":
            changed = [[group[0]] * 3 for group in refs]
        elif mode == "misfiled":
            # Rotate only after removing the target, to avoid re-introducing it.
            changed = [a[:2] + [b[0]] for a, b in zip(refs, refs[1:] + refs[:1])]
        elif mode == "empty_target":
            changed = [[] if i == label else group for i, group in enumerate(refs)]
        else:
            raise ValueError(mode)
        yield dict(req, support=changed), label, kind


def wording(data):
    # Exploratory, chosen after inspecting errors. Never used by the trainer
    # or the main benchmark. Keep all competing folders and queries unchanged.
    folders, refs, queries = data
    for original, longer, alternate in [
        ("自动扣款：管理周期性代扣授权", "自动扣款：管理周期性代扣授权、扣费通知和自动扣款的取消方式",
         "自动扣款：管理直接付款的授权"),
        ("企业融资：申请经营贷款", "企业融资：申请经营贷款、办理企业融资和管理已有贷款", "企业融资：申请商业贷款"),
    ]:
        target = folders.index(original)
        subset = [(doc, i) for doc, i in queries if i == target]
        for description in (original, longer, alternate):
            changed = folders.copy()
            changed[target] = description
            yield "wording-target", description, "0", requests((changed, refs, subset), "0")
            yield "wording-all", description, "0", requests((changed, refs, queries), "0")


def experiments():
    for split in ("dev", "test"):
        for name, group in phrases(split):
            yield "phrases-" + split, name, "0", requests(bare(group), "0")
            if split == "test":
                for shots in ("0", "1", "3"):
                    yield "phrases-described", name, shots, requests(group, shots)
                yield "phrases-test", name, "3", requests(bare(group), "3")
    folders, refs, queries = data = minds("zh-CN", short=True)
    yield from wording(data)
    for shots in ("0", "3"):
        for low, high in [(1, 5), (6, 10), (11, 15), (16, 19)]:
            group = [(doc, label) for doc, label in queries
                     if low <= sum(c.isalnum() for c in doc["note"]) <= high]
            yield "length", f"{low}-{high}", shots, requests((folders, refs, group), shots)
        yield "bare", "short-notes", shots, requests(bare(notes()), shots)
        yield "bare", "field", shots, chain.from_iterable(
            requests(bare(group), shots) for _, group in field_notes()
        )
        yield "references", "clean", shots, requests(data, shots)
    for count in (1, 2, 4, 8):
        yield "folders", str(count), "0", candidates(data, count)
    for mode in ("duplicate", "misfiled", "empty_target"):
        yield "references", mode, "3", noisy(data, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--binary", type=Path, default=BIN)
    args = parser.parse_args()
    writer = None
    for test, condition, shots, requests_iter in experiments():
        cases = list(requests_iter)
        for model in args.directories:
            result = replay(args.binary, model, cases, diagnose=True)
            row = dict(model=str(model), test=test, condition=condition, shots=shots, **result)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
