#!/usr/bin/env python3
"""Upload ``Original.zip`` to a free public Hugging Face dataset repository.

Usage (after `hf auth login` or setting HF_TOKEN):

    python scripts/upload_dataset_hf.py --repo-id <username>/ricevision-bd-dataset

The notebooks can then download the dataset automatically instead of using
Google Drive, which also works with the VS Code Google Colab extension.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASET_CARD = """---
license: cc-by-4.0
pretty_name: RiceVision BD - Original Rice Varieties Dataset
viewer: false
task_categories:
- image-classification
tags:
- rice
- agriculture
- bangladesh
- image-classification
---

# RiceVision BD — Original Rice Varieties Dataset (mirror)

Mirror of the **Original** part of *An Extensive Image Dataset for Classifying
Rice Varieties in Bangladesh* (Mendeley Data, CC BY 4.0).

- 19,000 images, 640×480, 38 balanced rice varieties (500 images per class).
- `Original.zip` (1.5 GB) extracts to `Original/<variety>/*.jpg`.
- Only the original images are used; the author-augmented set is not included.

## Citation

Md Tahsin, Md. Mafiul Hasan Matin, Mashrufa Khandaker, Redita Sultana Reemu,
Mehrab Islam Arnab, Mohammad Rifat Ahmmad Rashid, Md Mostofa Kamal Rasel,
Mohammad Manzurul Islam, Maheen Islam, Sawkat Ali (2024).
*An Extensive Image Dataset for Classifying Rice Varieties in Bangladesh* [Data set].
Mendeley Data, V1. https://doi.org/10.17632/2fgv99854n.1

Licence: CC BY 4.0.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Dataset repo id, e.g. username/ricevision-bd-dataset",
    )
    parser.add_argument(
        "--zip-path",
        default=str(ROOT / "data" / "Original.zip"),
        help="Path to Original.zip (default: data/Original.zip)",
    )
    parser.add_argument("--private", action="store_true", help="Create a private dataset repo")
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="Only upload the README dataset card (e.g. to add viewer: false without re-uploading 1.5 GB)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    zip_path = Path(args.zip_path)
    if not args.card_only and not zip_path.exists():
        print(f"Dataset zip not found: {zip_path}", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Install huggingface-hub first: pip install huggingface-hub", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN")
    repo_id = args.repo_id.removeprefix("datasets/").strip("/")
    api = HfApi(token=token)
    try:
        user = api.whoami(token=token)
        print(f"Authenticated as {user.get('name', 'unknown')}")
    except Exception as exc:
        print(
            "Not authenticated with Hugging Face. Run `hf auth login` "
            "(or `huggingface-cli login`) or set HF_TOKEN. "
            f"Details: {exc}",
            file=sys.stderr,
        )
        return 1

    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
        token=token,
    )
    if not args.card_only:
        size_gb = zip_path.stat().st_size / (1024 ** 3)
        print(f"Uploading {zip_path} ({size_gb:.2f} GB) to {repo_id} as Original.zip ...")
        api.upload_file(
            path_or_fileobj=str(zip_path),
            path_in_repo="Original.zip",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload Original.zip (19,000 images, 38 classes)",
            token=token,
        )
    else:
        print(f"Card-only update for {repo_id} (zip upload skipped).")
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add dataset card and citation",
        token=token,
    )
    print(f"Done: https://huggingface.co/datasets/{repo_id}")
    print(
        "Put this in notebooks/notebook_config.json:\n"
        f'  "hf_dataset_repo": "{repo_id}"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
