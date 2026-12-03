"""Run the local filing preview or replay its labeled examples."""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]
MAX_REQUEST = 1024 * 1024


def run_model(command, requests):
    lines = "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    process = subprocess.run(
        command, input=lines, capture_output=True, encoding="utf-8", timeout=30, check=True,
    )
    predictions = [json.loads(line) for line in process.stdout.splitlines()]
    if len(predictions) != len(requests):
        raise ValueError("Incomplete response")
    for index, request in zip(predictions, requests):
        if index is not None and (type(index) is not int or not 0 <= index < len(request["folders"])):
            raise ValueError("Invalid folder index")
    return predictions


def evaluate(command, fixture):
    cases = fixture["cases"]
    requests = []
    for examples in [False, True]:
        for case in cases:
            folders = case.get("folders", fixture["folders"])
            requests.append({
                "title": case["title"], "note": case["note"],
                "folders": [folder["description"] for folder in folders],
                "support": [folder["examples"] for folder in folders] if examples else [],
            })
    predictions = run_model(command, requests)
    for examples, offset in [(False, 0), (True, len(cases))]:
        results = predictions[offset:offset + len(cases)]
        correct = sum(actual == case["expected"] for case, actual in zip(cases, results))
        print(f"【{'有目录示例' if examples else '无目录示例'}】 {correct}/{len(cases)}")
        for case, request, actual in zip(cases, requests[offset:offset + len(cases)], results):
            def label(index):
                return "暂不推荐" if index is None else request["folders"][index].split("：", 1)[0]
            print(f"  {case['label']} · {label(actual)}（预期 {label(case['expected'])}）")


def serve(command, examples, port):
    assets = {
        "/": ("text/html", (PROJECT / "tools/preview.html").read_bytes()),
        "/examples": ("application/json", examples),
    }

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, mime, data):
            self.send_response(status)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, status, value):
            self.respond(status, "application/json", json.dumps(value, ensure_ascii=False).encode())

        def do_GET(self):
            asset = assets.get(self.path) if self.local_host() else None
            if asset is None:
                self.send_error(404)
            else:
                self.respond(200, *asset)

        def do_POST(self):
            if self.path != "/suggest" or not self.local_host():
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= MAX_REQUEST:
                    raise ValueError
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict) or not isinstance(request.get("folders"), list):
                    raise ValueError
                [prediction] = run_model(command, [request])
                self.json_response(200, {"index": prediction})
            except (ValueError, UnicodeDecodeError):
                self.json_response(400, {"error": "请检查文档和候选目录格式。"})
            except (OSError, subprocess.SubprocessError):
                self.json_response(500, {"error": "无法运行端侧模型，请检查模型文件。"})

        def local_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"在浏览器打开 http://127.0.0.1:{server.server_port}/，按 Ctrl+C 结束。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model-dir", type=Path, default=PROJECT / "models/local")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    binary = args.binary
    if binary is None:
        subprocess.run(["cargo", "build", "--release", "--locked"], cwd=PROJECT, check=True)
        target = PROJECT / os.environ.get("CARGO_TARGET_DIR", "target")
        binary = target / "release" / ("jotiva-cascade.exe" if os.name == "nt" else "jotiva-cascade")
    model_dir = args.model_dir.resolve()
    if not (model_dir / "lex.bin").is_file():
        parser.exit(
            2,
            f"未在 {model_dir} 找到模型参数文件（缺少 lex.bin）。\n"
            "请先从项目 Releases 下载并解压模型包到 models/local/，\n"
            "或参考 training/README.md 从公开语料复训生成模型，\n"
            "也可通过 --model-dir 指定已有模型目录。\n",
        )
    command = [binary.resolve(), "--model-dir", model_dir]
    try:
        run_model(command, [{"note": "", "folders": []}])
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, error.stderr or "无法加载端侧模型。\n")
    examples = (PROJECT / "examples/filing-cases.json").read_bytes()
    if args.evaluate:
        evaluate(command, json.loads(examples))
    else:
        serve(command, examples, args.port)


if __name__ == "__main__":
    main()
