#!/usr/bin/env python3
"""Publish trained weights to Hugging Face Hub and deploy the Docker Space.

Usage (after `hf auth login` or setting HF_TOKEN):

    python scripts/deploy_hf.py \
        --models-repo <username>/ricevision-bd-models \
        --space-repo <username>/ricevision-bd

- Trained models in ``models/`` are uploaded to the public model repo.
- A Docker Space (free CPU Basic) is created/updated and configured with the
  ``RICEVISION_HUB_REPO`` variable so it downloads the weights at startup.
- If ``--models-repo`` is omitted, local ``models/`` files are bundled into the
  Space itself instead (fine for MobileNetV2 ~14 MB; ResNet50 ~100 MB works too
  but Hub hosting keeps the Space image smaller).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_FILES = ("Dockerfile", "requirements-app.txt")
REQUIRED_MODELS = ("mobilenetv2.keras", "resnet50.keras")
SPACE_FRONTMATTER = """---
title: RiceVision BD
emoji: 🌾
colorFrom: green
colorTo: yellow
short_description: Identify 38 Bangladeshi rice varieties from a photo with Grad-CAM
sdk: docker
app_port: 7860
pinned: false
---
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-repo", help="HF model repo id, e.g. user/ricevision-bd-models")
    parser.add_argument("--space-repo", required=True, help="HF Space repo id, e.g. user/ricevision-bd")
    parser.add_argument("--private", action="store_true", help="Make repos private (not recommended for free demo)")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow deployment with fewer than the two required models (not recommended: PRD requires both)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Build staging folder and print plan without uploading")
    return parser.parse_args()


def copy_reports(stage: Path) -> None:
    reports_src = ROOT / "reports"
    if not reports_src.exists():
        (stage / "reports" / "figures").mkdir(parents=True, exist_ok=True)
        return

    def ignore(_directory, names):
        return {
            name
            for name in names
            if name in {"split_manifest.csv", "__pycache__"} or name.startswith(".ipynb")
        }

    shutil.copytree(reports_src, stage / "reports", ignore=ignore)


def build_stage(bundle_models: bool) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="ricevision_space_"))
    for filename in SPACE_FILES:
        shutil.copy2(ROOT / filename, temp_dir / filename)
    for directory in ("app", "src"):
        shutil.copytree(
            ROOT / directory,
            temp_dir / directory,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"),
        )
    copy_reports(temp_dir)
    (temp_dir / "models").mkdir(exist_ok=True)
    if (ROOT / "models" / "class_names.json").exists():
        shutil.copy2(ROOT / "models" / "class_names.json", temp_dir / "models" / "class_names.json")
    if bundle_models:
        for path in (ROOT / "models").glob("*"):
            if path.is_file() and path.suffix == ".keras":
                shutil.copy2(path, temp_dir / "models" / path.name)
    if not any((temp_dir / "models").iterdir()):
        (temp_dir / "models" / ".gitkeep").write_text("")
    docs_src = ROOT / "docs"
    if docs_src.exists():
        shutil.copytree(docs_src, temp_dir / "docs", ignore=shutil.ignore_patterns("__pycache__"))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (temp_dir / "README.md").write_text(SPACE_FRONTMATTER + "\n" + readme, encoding="utf-8")
    return temp_dir


def main() -> int:
    args = parse_args()
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Install huggingface-hub first: pip install huggingface-hub", file=sys.stderr)
        return 1

    api = HfApi()
    token = os.environ.get("HF_TOKEN")
    try:
        user = api.whoami(token=token)
        print(f"Authenticated as {user.get('name', 'unknown')}")
    except Exception as exc:
        if not args.dry_run:
            print(
                "Not authenticated with Hugging Face. Run `hf auth login` "
                "(or `huggingface-cli login`) or set HF_TOKEN. "
                f"Details: {exc}",
                file=sys.stderr,
            )
            return 1
        print(f"Dry run without Hugging Face authentication ({exc})")

    models_dir = ROOT / "models"
    model_files = [
        p for p in models_dir.glob("*")
        if p.is_file() and (p.suffix == ".keras" or p.name == "class_names.json")
    ] if models_dir.exists() else []
    local_keras = {p.name for p in model_files if p.suffix == ".keras"}
    local_missing = [name for name in REQUIRED_MODELS if name not in local_keras]

    if args.models_repo:
        if model_files:
            print(f"Uploading {len(model_files)} file(s) to model repo {args.models_repo} ...")
            if not args.dry_run:
                api.create_repo(
                    repo_id=args.models_repo,
                    repo_type="model",
                    private=args.private,
                    exist_ok=True,
                    token=token,
                )
                api.upload_folder(
                    repo_id=args.models_repo,
                    repo_type="model",
                    folder_path=str(models_dir),
                    allow_patterns=["*.keras", "class_names.json"],
                    commit_message="Add RiceVision BD trained models",
                    token=token,
                )
        else:
            print("No local model files found; assuming the weights already exist on the model repo.")

        if args.dry_run:
            if local_missing and local_keras:
                print(
                    "Warning: local models missing "
                    f"{local_missing}; dry-run does not verify the remote model repo. "
                    "Both MobileNetV2 and ResNet50 are required for deployment."
                )
        else:
            remote_files = set(
                api.list_repo_files(
                    repo_id=args.models_repo, repo_type="model", token=token
                )
            )
            missing_remote = [name for name in REQUIRED_MODELS if name not in remote_files]
            if missing_remote and not args.allow_partial:
                print(
                    f"ERROR: model repo {args.models_repo} is missing {missing_remote}. "
                    "RiceVision BD requires BOTH models (MobileNetV2 + ResNet50). "
                    "Run notebooks 02 and 03 first, then re-run this script "
                    "(use --allow-partial only for a temporary UI test).",
                    file=sys.stderr,
                )
                return 1
            if missing_remote:
                print(f"Warning: deploying with partial models; missing {missing_remote}.")
        bundle_models = False
    else:
        bundle_models = True
        if local_missing and not args.allow_partial:
            print(
                "ERROR: this project requires BOTH trained models: "
                f"{', '.join(REQUIRED_MODELS)}. Missing locally: {', '.join(local_missing)}. "
                "Run notebooks 02 and 03 first, or use --models-repo to point at a Hub repo "
                "that already has both weights (use --allow-partial only for a temporary UI test).",
                file=sys.stderr,
            )
            return 1
        if local_missing:
            print(f"Warning: deploying with partial models; missing {local_missing}.")

    stage = build_stage(bundle_models=bundle_models)
    try:
        print(f"Space staging folder: {stage}")
        staged = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
        print("Staged files:", len(staged), "— top level:", sorted({p.split('/')[0] for p in staged}))
        print(f"Creating/updating Docker Space {args.space_repo} ...")
        if not args.dry_run:
            api.create_repo(
                repo_id=args.space_repo,
                repo_type="space",
                space_sdk="docker",
                private=args.private,
                exist_ok=True,
                token=token,
            )
            if args.models_repo:
                try:
                    api.add_space_variable(
                        repo_id=args.space_repo,
                        key="RICEVISION_HUB_REPO",
                        value=args.models_repo,
                        token=token,
                    )
                except Exception as exc:
                    print(
                        "Could not set Space variable automatically. Set Variable "
                        f"`RICEVISION_HUB_REPO={args.models_repo}` manually in Space Settings. "
                        f"Details: {exc}",
                        file=sys.stderr,
                    )
            api.upload_folder(
                repo_id=args.space_repo,
                repo_type="space",
                folder_path=str(stage),
                commit_message="Deploy RiceVision BD Flask app",
                token=token,
            )
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    space_url = f"https://huggingface.co/spaces/{args.space_repo}"
    print(f"Done. Space: {space_url}")
    print("First build takes a few minutes; the free CPU Basic tier (2 vCPU, 16 GB RAM) is enough.")
    if args.dry_run:
        print("Dry run complete — nothing was uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
