"""Shared paths for training, evaluation and the Rust runtime."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA_DIR = Path(os.environ.get("JOTIVA_CASCADE_TRAINING_DATA_DIR", ROOT / "data")).resolve()
STATIC = DATA_DIR / "jot-static"
PURPOSE = DATA_DIR / "jot-purpose"
E5_DATA = DATA_DIR / "jot-e5"
MDN = DATA_DIR / "jot-mdn"
PACKED = Path(os.environ.get("JOTIVA_CASCADE_PACKED_DIR", ROOT / "packed")).resolve()
MODEL = Path(os.environ.get("JOTIVA_CASCADE_MODEL_DIR", PROJECT / "models/local")).resolve()
BINARY = "jotiva-cascade.exe" if os.name == "nt" else "jotiva-cascade"
TARGET = PROJECT / os.environ.get("CARGO_TARGET_DIR", "target")
BIN = Path(os.environ.get("JOTIVA_CASCADE_CLASSIFIER_BIN", TARGET / "release" / BINARY)).resolve()


def command(*args, model=MODEL):
    return [BIN, "--model-dir", model, *args]
