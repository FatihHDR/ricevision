#!/usr/bin/env python3
"""Pull models/reports synced to a Hugging Face model repo into this repo.

Useful after training on a remote Colab runtime (for example with the VS Code
Google Colab extension), where outputs were synced via ``notebooks/notebook_config.json``:

    python scripts/pull_hf_artifacts.py --models-repo <username>/ricevision-bd-models

Then commit ``reports/`` (and ``models/mobilenetv2.keras``) and deploy the Space.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hub import download_artifacts_from_hub  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-repo",
        required=True,
        help="HF model repo id, e.g. username/ricevision-bd-models",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local files with the Hub versions",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        files = download_artifacts_from_hub(
            args.models_repo,
            ROOT / "models",
            ROOT / "reports",
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"Could not download artifacts from {args.models_repo}: {exc}", file=sys.stderr)
        return 1
    print(f"Downloaded {len(files)} file(s) from {args.models_repo}")
    for path in files:
        print(" -", path)
    if not files:
        print(
            "Nothing downloaded. Check the repo id or use --overwrite if the files "
            "already exist locally."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
