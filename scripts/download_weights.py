"""Check and optionally download Dioptra's gitignored Tier-1A text model weights.

The LightGBM URL (``url_lgbm.txt``) and DOM (``dom_lgbm.txt``) models are committed
directly to git. Only the quantized DistilBERT INT8 ONNX directory
(``services/models/weights/text_engine/``, ~64 MB ONNX) is gitignored.

Usage:
    # Check local weight status
    python -m scripts.download_weights

    # Download a tarball or zip archive hosted on GitHub Releases / object storage
    DIOPTRA_TEXT_WEIGHTS_URL="https://.../text_engine.tar.gz" python -m scripts.download_weights
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from services.tier1_models.url_engine import DEFAULT_MODEL_PATH as URL_MODEL_PATH
from services.tier2_sandbox.dom_scorer import DEFAULT_DOM_MODEL_PATH as DOM_MODEL_PATH

TEXT_WEIGHTS_DIR = Path("services/models/weights/text_engine")
FUSION_ARTIFACT_PATH = Path("services/models/weights/meta_fusion.json")


def print_status() -> bool:
    """Report which model artifacts are present locally. Returns True if Tier-1A ONNX exists."""
    checks = [
        ("Tier-1A Text (ONNX INT8)", TEXT_WEIGHTS_DIR / "model_int8.onnx"),
        ("Tier-1A Tokenizer", TEXT_WEIGHTS_DIR / "tokenizer"),
        ("Tier-1B URL (LightGBM)", URL_MODEL_PATH),
        ("Tier-2 DOM (LightGBM)", DOM_MODEL_PATH),
        ("Meta-Fusion Artifact", FUSION_ARTIFACT_PATH),
    ]
    print("=== Dioptra Model Weight Status ===")
    text_ok = False
    for label, path in checks:
        exists = path.exists()
        if label == "Tier-1A Text (ONNX INT8)":
            text_ok = exists
        state = "OK" if exists else "MISSING"
        print(f"  [{state:7s}] {label}: {path}")
    return text_ok


def download_and_extract(url: str, dest_dir: Path) -> None:
    """Download a .tar.gz or .zip archive and extract it into ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / Path(url.split("?", 1)[0]).name
        print(f"Downloading {url} -> {archive_path} ...")
        urllib.request.urlretrieve(url, archive_path)
        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(dest_dir)
        elif archive_path.name.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(archive_path) as tf:
                tf.extractall(dest_dir, filter="data")
        else:
            shutil.copy2(archive_path, dest_dir / archive_path.name)
    print(f"Extracted weights to {dest_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or download Dioptra model weights.")
    parser.add_argument(
        "--url",
        default=os.environ.get("DIOPTRA_TEXT_WEIGHTS_URL"),
        help="Optional HTTPS URL for a text_engine archive (.tar.gz/.zip) or model_int8.onnx.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=TEXT_WEIGHTS_DIR,
        help=f"Destination directory (default: {TEXT_WEIGHTS_DIR}).",
    )
    args = parser.parse_args(argv)

    text_ok = print_status()
    if text_ok:
        return 0

    if not args.url:
        print(
            "\nTier-1A ONNX weights are missing. Provide --url or set DIOPTRA_TEXT_WEIGHTS_URL, "
            "or retrain locally with:\n"
            "  python -m services.tier1_models.train_text_engine --data-path data/email/dioptra_emails_12k.csv"
        )
        return 1

    download_and_extract(args.url, args.dest)
    return 0 if print_status() else 1


if __name__ == "__main__":
    raise SystemExit(main())
