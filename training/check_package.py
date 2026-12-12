"""Check a local release ZIP and compare inline/indexed requests on the given binary."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmark import notes, requests
from paths import BIN

FILES = {"lex.bin", "prefix.bin", "ids.bin", "center.bin", "whiten.bin", "policy.json",
         "LICENSE-model2vec.txt", "THIRD_PARTY_NOTICES.md"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(archive, destination):
    release = json.loads(archive.with_name("jotiva-cascade-release.json").read_text(encoding="utf-8"))
    version = release["tag_name"].removeprefix("v")
    check(archive.name == f"jotiva-cascade-model-{version}.zip", "Archive/version mismatch")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    check(release["assets"] == [{"name": archive.name, "size": archive.stat().st_size,
                                 "digest": f"sha256:{digest}"}], "Release metadata mismatch")
    with ZipFile(archive) as package:
        names = package.namelist()
        check(len(names) == len(FILES) + 1 and set(names) == FILES | {"manifest.json"}, "Unexpected ZIP members")
        manifest = json.loads(package.read("manifest.json"))
        check(manifest["format_version"] == 1 and manifest["model_version"] == version, "Unexpected model version")
        check(set(manifest["files"]) == FILES, "Invalid manifest")
        for name, entry in manifest["files"].items():
            with package.open(name) as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            check(entry == {"bytes": package.getinfo(name).file_size, "sha256": sha}, f"Invalid member {name}")
        destination.mkdir(parents=True, exist_ok=False)
        package.extractall(destination)
    return dict(version=version, zip_bytes=archive.stat().st_size, sha256=digest,
                runtime_bytes=sum(entry["bytes"] for name, entry in manifest["files"].items()
                                  if name.endswith(".bin") or name == "policy.json"))


def compare(binary, model, workdir):
    def invoke(records, *args):
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        return subprocess.run([binary, "--model-dir", model, *args], input=payload, encoding="utf-8",
                              check=True, stdout=subprocess.PIPE, timeout=60).stdout.splitlines()

    data = notes()
    total = 0
    for mode in ("0", "1", "2", "3", "mixed"):
        cases = [req for req, _, kind in requests(data, mode) if kind != "missing"]
        inputs = [{k: v for k, v in req.items() if k in {"note", "title"}} for req in cases]
        index = workdir / f"index-{mode}.bin"
        invoke([dict(note="", folders=cases[0]["folders"], support=cases[0]["support"])], "index", index)
        direct = invoke(cases)
        check(invoke(inputs, "indexed", index) == direct and len(direct) == len(inputs),
              f"Index predictions differ for {mode} references")
        total += len(cases)
    labels = [f"folder {n}" for n in range(254)]
    check(invoke([dict(note=labels[-1], folders=labels)]) == ["253"], "254-folder capacity failed")
    check(invoke([dict(note="", folders=labels[:2]), dict(note="😀", folders=labels[:2])]) == ["null", "null"],
          "Signal-free input was accepted")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--binary", type=Path, default=BIN)
    parser.add_argument("--extract", type=Path, help="Optional new destination directory")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder = args.extract or Path(tmp) / "model"
        report = unpack(args.archive, folder)
        report["indexed_matches"] = compare(args.binary, folder, Path(tmp))
        report["binary"] = subprocess.check_output([args.binary, "--version"], text=True).strip()
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
