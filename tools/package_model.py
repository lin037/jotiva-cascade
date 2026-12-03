"""Build a model-only release asset from an explicit, reviewed runtime directory."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
MODEL_FILES = (
    "lex.bin", "prefix.bin", "ids.bin", "center.bin", "whiten.bin",
    "policy.json",
)
NOTICES = ("LICENSE-model2vec.txt", "THIRD_PARTY_NOTICES.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PROJECT / "models/local")
    parser.add_argument("--include-technical", action="store_true", help="Include the MDN-derived technical policy")
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--release-metadata", type=Path,
        help="Write the public update metadata for a general-model GitHub Release",
    )
    args = parser.parse_args()
    if args.release_metadata:
        if args.include_technical:
            parser.error("Jotiva releases support the general model only")
        if args.output.name != f"jotiva-cascade-model-{args.version}.zip":
            parser.error("use jotiva-cascade-model-<version>.zip for release assets")
    files = {name: args.model_dir / name for name in MODEL_FILES}
    if args.include_technical:
        files["tech-policy.json"] = args.model_dir / "tech-policy.json"
    files.update({name: PROJECT / name for name in NOTICES})
    entries = {}
    for name, path in files.items():
        with path.open("rb") as stream:
            entries[name] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }

    manifest = {"format_version": 1, "model_version": args.version, "files": entries}
    with ZipFile(args.output, "x") as archive:
        archive.writestr(ZipInfo("manifest.json"), json.dumps(manifest, indent=2) + "\n")
        for name, path in files.items():
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            with path.open("rb") as source, archive.open(info, "w") as destination:
                shutil.copyfileobj(source, destination)
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(digest, args.output)
    if args.release_metadata:
        release = {
            "tag_name": f"v{args.version}",
            "assets": [{
                "name": args.output.name,
                "size": args.output.stat().st_size,
                "digest": f"sha256:{digest}",
            }],
        }
        with args.release_metadata.open("x", encoding="utf-8") as stream:
            json.dump(release, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
