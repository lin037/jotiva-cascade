"""Replay the same short-note task with different reference documents."""
import argparse
import json
from pathlib import Path
from random import Random

from benchmark import minds, replay, requests
from paths import BIN


def trials(count):
    folders, long_notes, rest = minds("zh-CN")
    for doc, i in rest:
        long_notes[i].append(doc["note"])
    _, _, short_queries = minds("zh-CN", short=True)
    short_notes = [[] for _ in folders]
    for doc, i in short_queries:
        short_notes[i].append(doc["note"])
    for seed in range(count):
        for key, pool in [("long", long_notes), ("short", short_notes)]:
            rng = Random(seed)
            refs = [rng.sample(sorted(group), 3) for group in pool]
            reserved = set(sum(refs, []))
            queries = [(doc, i) for doc, i in short_queries if doc["note"] not in reserved]
            yield key, seed, (folders, refs, queries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--binary", type=Path, default=BIN)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Expected a positive trial count")
    for pool, seed, data in trials(args.trials):
        for shots in ("1", "3", "mixed"):
            for model in args.directories:
                row = replay(args.binary, model, requests(data, shots))
                print(json.dumps(dict(model=str(model), references=pool, seed=seed, shots=shots, **row)), flush=True)


if __name__ == "__main__":
    main()
