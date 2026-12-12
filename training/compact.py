"""Rebuild the six-file model without changing the v0.1.1 inference ABI."""
import argparse
from collections import Counter, defaultdict
import json
import math
import re
import struct

import numpy as np
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import LANGS
from domains import english, massive, notebooks, t5_spellings, topics
from features import cache, check_array_math, enc, un
from pack import hash64
from paths import PACKED, STATIC

TEACHER = "BAAI/bge-small-zh-v1.5"
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
HAN = re.compile(r"[\u3400-\u9fff]+")
# The runtime inserts the space marker on both sides of ASCII punctuation.
SUFFIXES = ["▁.▁md", "▁.▁markdown", "▁.▁txt"]


def select_other(vocab, required, candidates, budget):
    # Many Latin-script pieces have the same Unigram score. Estimate whether a
    # spelling belongs to one of the training languages, including unseen names.
    def trigrams(i):
        text = "^" + vocab[i][0].lower() + "$"
        return [text[j:j + 3] for j in range(len(text) - 2)]

    support = Counter(g for i in required for g in trigrams(i))
    counts = support + Counter(g for i in candidates for g in trigrams(i))
    common = t5_spellings()
    probability = {g: math.log((support[g] + .35) / (n + 2)) for g, n in counts.items()}
    # A spelling model can score unseen pieces by word-initial, internal
    # and final n-grams. The model is only used for vocabulary selection.
    rows = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit_transform(
        vocab[i][0].replace("▁", " ") for i in required + candidates
    )
    labels = np.arange(rows.shape[0]) < len(required)
    classifier = LogisticRegression(C=2., class_weight="balanced", solver="liblinear", random_state=7)
    classifier.fit(rows, labels)
    evidence = classifier.decision_function(rows[len(required):])

    def priority(j):
        i = candidates[j]
        grams = trigrams(i)
        affinity = sum(probability[g] for g in grams) / len(grams)
        word, score = vocab[i]
        score += .5 * affinity + .3 * evidence[j] + 1.5 * (word.lower() in common)
        return len(word) != 1, -score

    return [candidates[j] for j in sorted(range(len(candidates)), key=priority)[:budget]]


def vocabulary(size):
    path = STATIC / "tokenizer.json"
    vocab = json.loads(path.read_text(encoding="utf-8"))["model"]["vocab"]
    tokenizer = Tokenizer.from_file(str(path))
    seen = set()
    for lang in LANGS:
        for item in tokenizer.encode_batch([r["utt"] for r in massive(lang)]):
            seen.update(item.ids)
    domains = english()[0] + notebooks()
    terms = {word for group in topics() for word in group}
    for folders in domains:
        texts = list(folders) + [s for notes in folders.values() for s in notes]
        for item in tokenizer.encode_batch(texts):
            seen.update(item.ids)
        for title in folders:
            terms.update(w for w in re.split("[：、]", title) if HAN.fullmatch(w) and len(w) == 2)

    han = [i for i, (t, _) in enumerate(vocab) if HAN.fullmatch(t) and len(t) <= 24]
    extra = sorted(terms - {vocab[i][0] for i in han})
    required = set(han) | seen
    ids = [i for i in sorted(required) if i > 1 and 0 < len(vocab[i][0]) <= 24]
    other = [
        i for i, (t, _) in enumerate(vocab) if i > 1 and i not in required
        and 0 < len(t) <= 24 and all(ord(c) < 0x250 or c == "▁" for c in t)
    ]
    # Prefer vocabulary attested by the training languages. Retain single characters
    # for names and identifiers that were not present in any training document.
    remaining = size - len(ids) - len(extra) - len(SUFFIXES)
    if not 0 <= remaining <= len(other):
        raise ValueError("Vocabulary budget cannot accommodate required pieces")
    ids.extend(select_other(vocab, ids, other, remaining))
    words = [vocab[i][0] for i in ids] + extra + SUFFIXES
    scores = [vocab[i][1] for i in ids] + [-16.] * len(extra) + [-4.] * len(SUFFIXES)
    return vocab, ids, words, scores


def read_embeddings(vocab, ids):
    path = STATIC / "model.safetensors"
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        spec = json.loads(f.read(length))["embeddings"]
    if spec["shape"] != [len(vocab), 256] or spec["dtype"] != "F32":
        raise ValueError("Unexpected base embedding shape or type")
    data = np.memmap(path, dtype="<f4", mode="r", offset=8 + length + spec["data_offsets"][0],
                     shape=tuple(spec["shape"]))
    return data[ids]


def teacher_vectors(words):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TEACHER, revision=REVISION)
    model = AutoModel.from_pretrained(TEACHER, revision=REVISION).eval()
    result = []
    with torch.inference_mode():
        for i in range(0, len(words), 256):
            batch = tokenizer(words[i:i + 256], padding=True, return_tensors="pt")
            result.append(model(**batch).last_hidden_state[:, 0].numpy().copy())
    return np.vstack(result)


def align(teacher, student):
    # PCA followed by orthogonal Procrustes. Fit the map only on shared words,
    # then place the new phrases in the same space as the Latin vocabulary.
    x = un(teacher)
    x -= x.mean(0)
    _, axes = np.linalg.eigh(x.T @ x)
    z = x @ axes[:, -256:]
    y = un(student)
    mean = y.mean(0)
    left, _, right = np.linalg.svd(z[:len(y)].T @ (y - mean), full_matrices=False)
    return un(z @ left @ right) + mean


def adapt(words, base, blend, shrink, teacher):
    rows = np.zeros((len(words), 256), dtype="f")
    rows[:len(base)] = base
    han = [i for i, w in enumerate(words) if HAN.fullmatch(w)]
    shared = [i for i in han if i < len(base)]
    target = align(teacher, rows[shared])
    lengths = np.linalg.norm(rows[han], axis=1, keepdims=True)
    lengths[len(shared):] = 10.
    # Soften extreme norms without giving common particles the same weight as nouns.
    lengths = 10. * (np.maximum(lengths, 1.) / 10.) ** (1. - shrink)
    target[:len(shared)] = (1. - blend) * un(rows[shared]) + blend * target[:len(shared)]
    rows[han] = un(target) * lengths
    rows[[i for i, t in enumerate(words) if not any(c.isalnum() for c in t)]] *= .15
    return rows


def retrofit(words, vectors, strength):
    """One simultaneous update using topic centroids, not fixed destination labels."""
    indices = {word: i for i, word in enumerate(words)}
    adjacent = defaultdict(list)
    for topic in topics():
        ids = [indices[word] for word in topic]
        center = un(un(vectors[ids]).sum(0))
        for i in ids:
            adjacent[i].append(center)
    result = vectors.copy()
    for i, centers in adjacent.items():
        direction = un(vectors[i]) + strength * np.mean(centers, axis=0)
        result[i] = un(direction) * np.linalg.norm(vectors[i])
    return result


def rotate(words, vectors, strength):
    """Align Chinese to English while staying close to the original multilingual space."""
    parallel = [{row["id"]: row["utt"] for row in massive(lang)} for lang in ("zh-CN", "en-US")]
    ids = sorted(parallel[0].keys() & parallel[1].keys())
    x, y = [enc([rows[i] for i in ids]) for rows in parallel]
    cross = (x - x.mean(0)).T @ (y - y.mean(0))
    prior = np.linalg.norm(cross, "nuc") / cross.shape[0] / strength
    left, _, right = np.linalg.svd(cross + prior * np.eye(cross.shape[0]), full_matrices=False)
    han = [i for i, w in enumerate(words) if HAN.fullmatch(w)]
    vectors[han] = vectors[han] @ left @ right


def calendar_vectors():
    """Give alternate spellings the same year, quarter or month representation."""
    # Adjacent dates in the source model have almost identical directions.
    # Use an orthogonal codebook for exact matches, with a shared component
    # between a month and its calendar quarter. No year-specific destinations.
    numbers = "一 二 三 四 五 六 七 八 九 十 十一 十二".split()
    basis = np.linalg.qr(np.random.default_rng(37).standard_normal((256, 256)))[0]
    dates = {}

    def add(forms, vector):
        for form in forms:
            dates[form] = dates["▁" + form] = vector

    for year in range(1900, 2100):
        add([str(year), f"{year}年"], 9. * basis[year - 1900])
    for q, number in enumerate(numbers[:4], 1):
        add([f"Q{q}", f"q{q}", f"{number}季度", f"第{number}季度", f"{q}季度", f"第{q}季度"],
            10. * basis[200 + q])
    for month, number in enumerate(numbers, 1):
        q = (month - 1) // 3 + 1
        add([f"{month}月", f"{month:02d}月", f"{number}月"],
            11. * un(basis[200 + q] + 1.15 * basis[210 + month]))
    return dates


def merge_dates(words, scores, vectors):
    dates = calendar_vectors()
    indices = {w: i for i, w in enumerate(words)}
    extra = [word for word in dates if word not in indices]
    indices.update({w: len(words) + i for i, w in enumerate(extra)})
    rows = np.zeros((len(indices), 256), dtype="f")
    rows[:len(words)] = vectors
    scores = scores + [-6.] * len(extra)
    for word, vector in dates.items():
        rows[indices[word]] = vector
        scores[indices[word]] = -6.
    return words + extra, scores, rows


def boundary_vectors(words, scores, vectors, strength, groups):
    """Learn word-initial pieces while preserving segmentations inside longer words."""
    terms = list(dict.fromkeys(w for group in groups for w in group))
    # Measure the original composition of each term with the deployed tokenizer.
    # The space marker already occurs after whitespace and ASCII punctuation.
    embedded = dict(zip(terms, un(enc(terms)), strict=True))
    related = defaultdict(list)
    for group in groups:
        head, *members = group
        center = un(sum(embedded[w] for w in group))
        related[head].append(center)
        for word in members:
            related[word].append(un(center + .6 * embedded[head]))
    index = {w: i for i, w in enumerate(words)}
    extra = ["▁" + w for w in related if "▁" + w not in index]
    index.update({w: len(words) + i for i, w in enumerate(extra)})
    rows = np.vstack((vectors, np.zeros((len(extra), 256), dtype="f")))
    scores = scores + [-6.] * len(extra)
    for term, neighbors in related.items():
        i = index["▁" + term]
        scores[i] = -6.
        rows[i] = 10. * un(embedded[term] + strength * np.mean(neighbors, axis=0))
    return words + extra, scores, rows


def write_lexicon(directory, words, scores, vectors):
    directory.mkdir(exist_ok=True, parents=True)
    if not np.isfinite(vectors).all() or len(set(words)) != len(words):
        raise ValueError("Invalid or duplicate vocabulary rows")
    scale = np.maximum(np.abs(vectors).max(axis=1) / 127, 1e-12)
    quantized = np.rint(vectors / scale[:, None]).clip(-127, 127).astype("i1")
    prefixes = {}
    with (directory / "lex.bin").open("wb") as out:
        for i, (word, score) in enumerate(zip(words, scores, strict=True)):
            for length in range(1, len(word)):
                prefixes.setdefault(hash64(word[:length]), 0)
            key = hash64(word)
            if prefixes.get(key) or not key:
                raise ValueError("Vocabulary hash collision")
            prefixes[key] = i + 1
            out.write(struct.pack("<Qff", key, score, scale[i]))
            out.write(quantized[i].tobytes())
    # Keep an empty slot and a load factor below 70% for linear probing.
    slots = 1 << (len(prefixes) * 10 // 7).bit_length()
    keys = np.zeros(slots, dtype="<u8")
    ids = np.zeros(slots, dtype="<u4")
    for h, token in prefixes.items():
        if not h:
            raise ValueError("Prefix hash cannot be zero")
        k = h % slots
        while keys[k]:
            k = (k + 1) % slots
        keys[k] = h
        ids[k] = token
    keys.tofile(directory / "prefix.bin")
    ids.tofile(directory / "ids.bin")
    print(f"{len(words)} tokens, {len(prefixes)} prefixes, {slots} slots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=78000, help="Budget before calendar and word-initial forms")
    parser.add_argument("--boundary", type=float, default=.65, help="Word-initial topic influence, 0 to disable")
    parser.add_argument("--no-calendar", action="store_true")
    parser.add_argument("--blend", type=float, default=.30)
    parser.add_argument("--shrink", type=float, default=.80)
    parser.add_argument("--retrofit", type=float, default=1.2)
    parser.add_argument("--rotation", type=float, default=.25)
    args = parser.parse_args()
    check_array_math()
    if not (0 <= args.blend <= 1 and 0 <= args.shrink <= 1 and
            args.retrofit >= 0 and args.rotation >= 0 and args.boundary >= 0):
        parser.error("Expected blend and shrink in [0, 1] and nonnegative lexical strengths")
    vocab, ids, words, scores = vocabulary(args.size)
    base = read_embeddings(vocab, ids)
    han = [w for w in words if HAN.fullmatch(w)]
    vectors = adapt(words, base, args.blend, args.shrink, teacher_vectors(han))
    vectors = retrofit(words, vectors, args.retrofit)
    if args.rotation:
        # Measure the deployed tokenizer's outputs before rotating the floating
        # point source rows. The second export is not a second quantization.
        write_lexicon(PACKED, words, scores, vectors)
        rotate(words, vectors, args.rotation)
    if not args.no_calendar:
        words, scores, vectors = merge_dates(words, scores, vectors)
    if args.boundary:
        write_lexicon(PACKED, words, scores, vectors)
        cache.clear()
        words, scores, vectors = boundary_vectors(words, scores, vectors, args.boundary, topics("boundaries.tsv"))
    write_lexicon(PACKED, words, scores, vectors)
    cache.clear()


if __name__ == "__main__":
    main()
