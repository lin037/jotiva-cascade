"""Shared features for fitting the two ranking policies."""
from collections import defaultdict
import json
import subprocess

import numpy as np
from sklearn.linear_model import LogisticRegression

from data import sha
from paths import PACKED, command

cache = {}


def check_array_math():
    # Regression probe for an incompatible CPython 3.14 + NumPy 2.2 build.
    # Large, locally owned arrays were being reused while still live.
    a = np.full(65536, 2.)
    b = np.full(65536, 3.)
    results = [a + b, a + b, a + .5 * b]
    if a[0] != 2 or b[0] != 3 or [r[0] for r in results] != [5., 5., 3.5]:
        raise RuntimeError("Array arithmetic modified its inputs. Install training/requirements-compact.txt")


def enc(texts):
    missing = list(dict.fromkeys(text for text in texts if text not in cache))
    if missing:
        payload = "".join(json.dumps({"note": text}) + "\n" for text in missing)
        result = subprocess.run(
            command("binary", model=PACKED), input=payload.encode(),
            capture_output=True, check=True,
        )
        vectors = np.frombuffer(result.stdout, "<f4").reshape(len(missing), 256)
        cache.update(zip(missing, vectors))
    return np.stack([cache[text] for text in texts])


def un(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def blocks(rows, shots, matrix, encode):
    grouped = defaultdict(list)
    for language, request, expected in rows:
        grouped[language, tuple(request["folders"])].append((request["note"], expected))

    result = []
    for (language, folders), items in grouped.items():
        labels = np.array([target for _, target in items])
        notes = un(encode([text for text, _ in items]) @ matrix)
        descriptions = un(encode(folders) @ matrix)
        support_ids = [
            sorted(np.flatnonzero(labels == index), key=lambda i: sha(items[i][0]))[:3]
            for index in range(len(folders))
        ]
        held = sorted(set(range(len(items))) - {index for group in support_ids for index in group})
        references = [notes[group] for group in support_ids]
        notes, labels = notes[held], labels[held]

        base = notes @ descriptions.T
        center = near = base
        if shots:
            center = notes @ un(np.stack([group[:shots].mean(0) for group in references])).T
            near = np.stack([(notes @ group[:shots].T).max(1) for group in references], axis=1)
        result.append((language, np.stack([base, center, near], axis=2), labels))
    return result


def pair_rows(groups, weights):
    result = []
    for language, features, labels in groups:
        for scores, target in zip(features @ weights, labels):
            for missing in (False, True):
                ranked = scores.copy()
                if missing:
                    ranked[target] = -np.inf
                first, second = np.argsort(-ranked, kind="stable")[:2]
                result.append((language, ranked[first], ranked[first] - ranked[second], first == target and not missing, missing))
    return result


def gate(pairs, weights=None):
    features = np.array([row[1:3] for row in pairs])
    correct = np.array([row[3] for row in pairs])
    missing = np.array([row[4] for row in pairs])
    if weights is None:
        mean = features.mean(0)
        spread = features.std(0).clip(1e-8)
        weights = LogisticRegression().fit((features - mean) / spread, correct).coef_[0] / spread
    scores = features @ weights
    threshold = max(
        np.unique(scores), key=lambda value: np.count_nonzero(
            ((scores >= value) & correct) | ((scores < value) & missing)
        ),
    )
    return weights, threshold


def accuracy(pairs, weights, threshold):
    correct = 0
    for _, score, gap, matched, missing in pairs:
        predicts = score * weights[0] + gap * weights[1] >= threshold
        correct += int((predicts and matched) or (not predicts and missing))
    return correct / len(pairs)
