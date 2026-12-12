"""Fit on changing folder sets. The old Rust runtime still consumes three features."""
import argparse
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

from data import LANGS
from domains import SCENARIOS, by_intent, clinc, english, massive, metric_groups, notebooks, scenarios
from features import check_array_math, enc, un
from paths import PACKED


def fit_metric(books, regularization=4.):
    groups = list(metric_groups(books))
    vectors = enc([s for notes in groups for s in notes])
    blocks = np.split(vectors, np.cumsum(list(map(len, groups)))[:-1])
    residual = np.vstack([x - x.mean(0) for x in blocks])
    eig, basis = np.linalg.eigh(residual.T @ residual)
    transform = (basis * (1 + regularization * eig / eig.mean()) ** -.5) @ basis.T
    offset = vectors.mean(0)
    # Reduce the shared language signal. Fold this into the existing projection
    # so mixed-language folders need no language detector at inference time.
    means = []
    for language in LANGS:
        raw = enc([r["utt"] for r in massive(language)])
        means.append(un((raw - offset) @ transform).mean(0))
    _, _, basis = np.linalg.svd(means - np.mean(means, axis=0), full_matrices=False)
    directions = basis[:len(LANGS) - 1]
    transform -= .35 * (transform @ directions.T @ directions)
    return offset, transform


def features(library, project, *, kind="full", unrelated=()):
    # The same held-out queries are used for every support count.
    folders = list(library)
    if kind == "names":
        folders = [name.split("：")[0] + "：" for name in folders]
    if kind == "codes":
        folders = [f"#{n + 1}：" for n in range(len(folders))]
    groups = list(library.values())
    examples = [s for group in groups for s in group[:3]]
    queries = [s for group in groups for s in group[3:]]
    labels = [n for n, group in enumerate(groups) for _ in group[3:]]
    if kind == "names":
        queries = [f"# {s}" if i % 2 else f"{s}.md {s}" for i, s in enumerate(queries)]
    q = project(queries + list(unrelated))
    labels.extend([-1] * len(unrelated))
    description = q @ project(folders).T
    refs = project(examples).reshape(len(folders), 3, -1)
    scores = [np.repeat(description[:, :, None], 3, axis=2)]
    for count in (1, 2, 3):
        sample = refs[:, :count]
        center = q @ un(sample.sum(1)).T
        nearest = (sample @ q.T).max(1).T
        scores.append(np.stack([description, center, nearest], axis=2))
    mixed = np.stack([scores[i % 4][:, i] for i in range(len(folders))], axis=1)
    scores.append(mixed)
    return np.asarray(labels), scores


def chunks(library, count):
    items = list(library.items())
    return [dict(items[i:i + count]) for i in range(0, len(items), count)]


def training_blocks(project, books):
    bank, intents = english()[0]
    pools = [
        [bank], chunks(intents, 20), [scenarios("train")],
        [by_intent(lang) for lang in LANGS],
        books, chunks({k: v for book in books for k, v in book.items()}, 16),
    ]
    for libraries in pools:
        for library in libraries:
            for kind in ("full", "names", "codes"):
                labels, scores = features(library, project, kind=kind)
                # No signal for arbitrary aliases without examples.
                modes = [1, 3] if kind == "codes" else [1, 2, 3, 4]
                weight = (.55 if kind == "codes" else 1.) / len(libraries) / len(modes)
                for i in modes:
                    yield labels, scores[i], weight


def fit_rank(project, books):
    batches = list(training_blocks(project, books))

    def loss(rank):
        value, gradient = .0005 * (rank @ rank), .001 * rank
        for y, x, weight in batches:
            logits = x @ rank
            normalizer = logsumexp(logits, axis=1)
            value += weight * np.mean(normalizer - logits[np.arange(len(y)), y])
            probs = np.exp(logits - normalizer[:, None])
            probs[np.arange(len(y)), y] -= 1
            gradient += weight * np.einsum("ij,ijk->k", probs, x) / len(y)
        return value, gradient

    solution = minimize(loss, np.ones(3), jac=True, bounds=[(0, None)] * 3, method="L-BFGS-B")
    if not solution.success:
        raise RuntimeError(solution.message)
    # Preserve a second estimate for collections with informative references
    # but opaque names. Average in score space, so inference still uses one dot.
    labels, matrices = features(english()[0][0], project)
    x = matrices[3]
    y = np.arange(x.shape[1]) == labels[:, None]
    ref = LogisticRegression(class_weight="balanced").fit(x.reshape(-1, 3), y.ravel()).coef_[0]
    return .5 * (solution.x / solution.x.sum() + ref / ref.sum())


def validation_blocks(project, seed):
    bank, intents = english()[1]
    unknown = [s for s, _ in clinc()["oos_val"]]
    chinese = scenarios("dev")
    cross = {key: chinese[title] for key, title in SCENARIOS.items()}
    libraries = [
        (bank, "full", []), (intents, "full", unknown), (chinese, "full", []),
        (chinese, "names", []), (intents, "codes", []), (cross, "full", []),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(2):
        # Change both the exemplars and the folder receiving each support count.
        for groups, kind, extra in libraries + [
            ({k: bank[k] for k in rng.choice(list(bank), 6, replace=False)}, "full", []),
            ({k: intents[k] for k in rng.choice(list(intents), 5, replace=False)}, "full", unknown),
            ({k: chinese[k] for k in rng.choice(list(chinese), 4, replace=False)}, "full", []),
        ]:
            sample = {name: rng.permutation(groups[name]).tolist() for name in rng.permutation(list(groups))}
            labels, scores = features(sample, project, kind=kind, unrelated=extra)
            for mode, x in enumerate(scores):
                if kind == "codes" and mode not in (1, 3):
                    continue
                yield labels, x, mode


def pairs(labels, scores):
    present = labels >= 0
    valid = scores[present]
    missing = scores.copy()
    missing[np.flatnonzero(present), labels[present]] = -np.inf
    correct = valid.argmax(axis=1) == labels[present]

    def best(x):
        top = np.sort(x, axis=1)[:, -2:]
        return np.stack([top[:, 1], top[:, 1] - top[:, 0]], axis=1)

    return best(valid), correct, best(missing)


def calibrate(batches, ratios, penalty=2.):
    # Macro-average across collections. Reward true positives, penalize choosing
    # a wrong folder both when the target exists and when it has been removed.
    trials = []
    floors = np.arange(48, 81) / 100

    def above(values):
        return len(values) - np.searchsorted(np.sort(values), floors)

    for ratio in ratios:
        gate = np.array([1., ratio])
        totals = np.zeros_like(floors)
        for good, correct, absent in batches:
            ranked = good @ gate
            tp = above(ranked[correct]) / len(good)
            wrong = above(ranked[~correct]) / len(good)
            fp = above(absent @ gate) / len(absent)
            totals += tp - penalty * (wrong + fp)
        i = totals.argmax()
        trials.append((totals[i] / len(batches), ratio, floors[i]))
    return max(trials)


def fit_policy(project, books):
    rank = fit_rank(project, books)
    one, rest = [], []
    # The best margin changes with the selected references. Fit one policy
    # across ten draws, including different subsets of the validation folders.
    for seed in (19, 71, 113, 213, 1199):
        for labels, x, mode in validation_blocks(project, seed):
            (one if mode == 1 else rest).append(pairs(labels, x @ rank))
    _, ratio, threshold = calibrate(rest, np.arange(10, 25) / 10)
    # A single exemplar has no variance reduction from averaging its neighbors.
    _, _, one_threshold = calibrate(one, [ratio], penalty=1.8)
    return dict(rank=rank.tolist(), gate=[1., float(ratio)], threshold=float(threshold),
                one_reference_threshold=float(one_threshold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-contrastive", action="store_true")
    parser.add_argument("--no-notebooks", action="store_true",
                        help="Hold the lexicon fixed and exclude notebook labels from projection and ranking")
    args = parser.parse_args()
    check_array_math()
    books = [] if args.no_notebooks else notebooks()
    offset, transform = fit_metric(books)
    if not args.no_contrastive:
        from contrastive import train
        transform = train(offset, transform, books)

    def project(texts):
        return un((enc(texts) - offset) @ transform)

    policy = fit_policy(project, books)
    offset.astype("<f4").tofile(PACKED / "center.bin")
    transform.astype("<f4").tofile(PACKED / "whiten.bin")
    (PACKED / "policy.json").write_text(json.dumps(policy) + "\n", encoding="utf-8")
    print(policy)


if __name__ == "__main__":
    main()
