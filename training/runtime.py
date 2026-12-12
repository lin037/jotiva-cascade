"""Compare cold start, cached inline JSONL round trips and peak RSS on macOS/Linux."""
import argparse
import json
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
from time import perf_counter_ns

from paths import BIN, PROJECT


def measure(binary, directory, payloads, repeat):
    t0 = perf_counter_ns()
    with subprocess.Popen([binary, "--model-dir", directory], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        latencies = []
        for i in range(repeat + 1):
            start = perf_counter_ns()
            process.stdin.write(payloads[i % len(payloads)])
            process.stdin.flush()
            line = process.stdout.readline()
            now = perf_counter_ns()
            if not line:
                raise RuntimeError("Missing prediction")
            json.loads(line)
            if i == 0:
                first = (now - t0) / 1e6
            else:
                latencies.append((now - start) / 1e3)
        process.stdin.close()
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode != 0:
            raise RuntimeError(f"Classifier exited with {process.returncode}")
    rss = usage.ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024)
    return first, median(latencies), quantiles(latencies, n=100)[94], rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--binary", type=Path, default=BIN)
    parser.add_argument("--runs", type=int, default=11)
    parser.add_argument("--repeat", type=int, default=500)
    args = parser.parse_args()
    if args.runs < 1 or args.repeat < 2:
        parser.error("Expected at least one run and two timed requests")
    fixture = json.loads((PROJECT / "examples/short-notes.json").read_text(encoding="utf-8"))
    folders = fixture["folders"]
    shared = dict(folders=[g["description"] for g in folders], support=[g["examples"] for g in folders])
    payloads = []
    for group in folders:
        for value in group["queries"]:
            title, note = ("", value) if isinstance(value, str) else value
            payloads.append((json.dumps(dict(shared, title=title, note=note), ensure_ascii=False) + "\n").encode())
    runs = {directory: [] for directory in args.directories}
    for i in range(args.runs):
        for directory in args.directories[::1 if i % 2 == 0 else -1]:
            runs[directory].append(measure(args.binary, directory, payloads, args.repeat))
    for directory, measurements in runs.items():
        summaries = [round(median(values), 3) for values in zip(*measurements)]
        print(json.dumps(dict(model=str(directory), runs=args.runs, repeat=args.repeat,
                              first_ms=summaries[0], p50_us=summaries[1], p95_us=summaries[2],
                              peak_rss_mib=summaries[3])))


if __name__ == "__main__":
    main()
