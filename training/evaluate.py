"""Replay the deployed Rust model on MInDS, with and without directory references."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

from data import LANGS, mindsets, sha
from paths import MODEL, command


def queries(rows, shots):
    groups = defaultdict(list)
    for _, request, target in rows:
        groups[target].append(request["note"])
    folders = rows[0][1]["folders"]
    examples = [sorted(groups[i], key=sha)[:3] for i in range(len(folders))]
    reference_texts = {text for group in examples for text in group}
    for _, request, target in rows:
        if request["note"] in reference_texts:
            continue
        support = examples if shots else []
        yield dict(note=request["note"], folders=folders, support=support), target
        # Remove the correct folder and its references together.
        yield dict(
            note=request["note"],
            folders=folders[:target] + folders[target + 1:],
            support=support[:target] + support[target + 1:],
        ), None


def summarize(counts):
    tp = counts["tp"]
    tn = counts["tn"]
    fp_missing = counts["fp_missing"]
    wrong_dir = counts["wrong_dir"]
    reject_present = counts["reject_present"]
    present = tp + wrong_dir + reject_present
    missing = tn + fp_missing
    total = present + missing
    recommended_present = tp + wrong_dir
    recommended_all = tp + wrong_dir + fp_missing
    return {
        "precision_present": round(tp / recommended_present, 4) if recommended_present else None,
        "recall_present": round(tp / present, 4) if present else None,
        "specificity_missing": round(tn / missing, 4) if missing else None,
        "false_positive_missing_rate": round(fp_missing / missing, 4) if missing else None,
        "overall_precision": round(tp / recommended_all, 4) if recommended_all else None,
        "overall_accuracy": round((tp + tn) / total, 4) if total else None,
    }


def evaluate(rows, shots, model):
    pairs = list(queries(rows, shots))
    payload = "".join(json.dumps(request, ensure_ascii=False) + "\n" for request, _ in pairs)
    result = subprocess.run(command(model=model), input=payload, capture_output=True, encoding="utf-8", check=True)
    counts = Counter({"tp": 0, "tn": 0, "fp_missing": 0, "wrong_dir": 0, "reject_present": 0})
    for (request, target), line in zip(pairs, result.stdout.splitlines(), strict=True):
        actual = json.loads(line)
        if actual is not None and (type(actual) is not int or not 0 <= actual < len(request["folders"])):
            raise ValueError(f"Invalid folder index: {actual!r}")
        if actual is None:
            outcome = "tn" if target is None else "reject_present"
        elif actual == target:
            outcome = "tp"
        else:
            outcome = "fp_missing" if target is None else "wrong_dir"
        counts[outcome] += 1
    return dict(requests=len(pairs), **counts, metrics=summarize(counts))


def format_markdown(report):
    lines = [
        "| 场景 | 参考数 | 总请求 | TP | 漏推(reject) | 错推(wrong_dir) | TN | 缺失误推(fp_missing) | 存在精确率 | 存在召回率 | 缺失拒识率 | 总体准确率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def pct(value):
        return "-" if value is None else f"{value * 100:.1f}%"

    for scenario, runs in report.items():
        for shots, r in runs.items():
            m = r["metrics"]
            lines.append(
                f"| `{scenario}` | {shots} | {r['requests']} | {r['tp']} | {r['reject_present']} | "
                f"{r['wrong_dir']} | {r['tn']} | {r['fp_missing']} | "
                f"{pct(m['precision_present'])} | {pct(m['recall_present'])} | "
                f"{pct(m['specificity_missing'])} | {pct(m['overall_accuracy'])} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument(
        "--all-langs",
        action="store_true",
        help="Evaluate same-language benchmarks for all MInDS languages in addition to zh-CN -> en-US",
    )
    parser.add_argument("--markdown", action="store_true", help="Print a Markdown summary table instead of JSON")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    multilingual = mindsets()
    by_lang = {
        lang: [(l, req, target) for l, req, target in multilingual if l == lang]
        for lang in LANGS
    }
    english_folders = by_lang["en-US"][0][1]["folders"]
    zh_to_en = [
        (lang, {**request, "folders": english_folders}, target)
        for lang, request, target in by_lang["zh-CN"]
    ]

    scenarios = [("zh-CN_documents_en-US_folders", zh_to_en)]
    if args.all_langs:
        for lang in LANGS:
            scenarios.append((f"{lang}_documents_{lang}_folders", by_lang[lang]))

    report = {
        name: {str(shots): evaluate(rows, shots, model_dir) for shots in (0, 3)}
        for name, rows in scenarios
    }
    if args.markdown:
        print(format_markdown(report))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
