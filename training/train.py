"""Fit the general projection, ranking weights and abstention threshold."""
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

from data import LANGS, bank, bankset, sha
from features import accuracy, blocks, enc, gate, pair_rows, un
from paths import E5_DATA, PACKED

TRIALS = [(0, 0), (1, 0), (0, 1), (1, .25), (1, 1), (1, 4)]


def fit_metric():
    bank_notes, training_keys, _, _ = bank()
    groups = [sorted(set(bank_notes[key]), key=sha)[:65] for key in training_keys]
    for language in LANGS:
        intents = defaultdict(set)
        with (E5_DATA / "1.1/data" / f"{language}.jsonl").open(encoding="utf-8") as dataset:
            for line in dataset:
                row = json.loads(line)
                if row["partition"] == "train":
                    intents[row["intent"]].add(row["utt"])
        groups.extend(sorted(notes, key=sha)[:65] for notes in intents.values())
    arrays = [enc(group) for group in groups]
    center = np.vstack(arrays).mean(0)
    residual = np.vstack([array - array.mean(0) for array in arrays])
    covariance = residual.T @ residual / len(residual)
    values, vectors = np.linalg.eigh(covariance)
    return center, values / values.mean(), vectors


def fit_policy(training, validation, shots, center, values, vectors):
    identity = np.eye(256, dtype="f")
    trials = []
    for use_center, regularization in TRIALS:
        offset = use_center * center
        transform = (vectors * ((1 + regularization * values) ** -.5)) @ vectors.T if regularization else identity
        def project(texts):
            return un((enc(texts) - offset) @ transform)

        groups = blocks(training, shots, identity, project)
        x = np.vstack([features.reshape(-1, 3) for _, features, _ in groups])
        y = np.concatenate([
            (np.arange(features.shape[1]) == labels[:, None]).ravel()
            for _, features, labels in groups
        ])
        rank = LogisticRegression(class_weight="balanced").fit(x, y).coef_[0]
        pairs = pair_rows(blocks(validation, shots, identity, project), rank)
        weights, threshold = gate(pairs)
        score = accuracy(pairs, weights, threshold)
        trials.append((score, offset, transform, rank, weights, threshold))
    return max(trials, key=lambda trial: trial[0])


def main():
    center, values, vectors = fit_metric()
    _, training_keys, validation_keys, _ = bank()
    training, validation = map(bankset, (training_keys, validation_keys))
    score, offset, transform, rank, weights, threshold = fit_policy(
        training, validation, 3, center, values, vectors,
    )
    offset.astype("<f4").tofile(PACKED / "center.bin")
    transform.astype("<f4").tofile(PACKED / "whiten.bin")
    def project(texts):
        return un((enc(texts) - offset) @ transform)

    identity = np.eye(256, dtype="f")
    one_reference_pairs = pair_rows(blocks(validation, 1, identity, project), rank)
    _, one_reference_threshold = gate(one_reference_pairs, weights=weights)
    policy = dict(
        rank=rank.tolist(),
        gate=weights.tolist(),
        threshold=float(threshold),
        one_reference_threshold=float(one_reference_threshold),
    )
    (PACKED / "policy.json").write_text(json.dumps(policy))
    print(f"Validation accuracy: {score:.4f}")


if __name__ == "__main__":
    main()
