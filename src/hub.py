"""Hugging Face Hub helpers for model weights, reports and dataset downloads.

- The web app downloads missing weights on startup via ``RICEVISION_HUB_REPO``.
- The notebooks restore/sync ``models/`` + ``reports/`` to a free public model
  repo so remote Colab runtimes (including the VS Code Colab extension) keep
  their outputs between sessions.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)

DEFAULT_FILES = ("class_names.json", "mobilenetv2.keras", "resnet50.keras")


def normalize_repo_id(value: str | None) -> str:
    value = (value or "").strip()
    if value.startswith("https://huggingface.co/"):
        value = value[len("https://huggingface.co/"):]
    for prefix in ("datasets/", "models/", "spaces/"):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return value.strip("/")


def ensure_models_from_hub(
    models_dir: Path,
    repo_id: str | None = None,
    files: tuple[str, ...] = DEFAULT_FILES,
) -> list[str]:
    """Download missing model files from a Hugging Face Hub repo (used by the app)."""
    repo_id = normalize_repo_id(repo_id or os.environ.get("RICEVISION_HUB_REPO", ""))
    if not repo_id:
        return []
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in files if not (models_dir / name).exists()]
    if not missing:
        return []

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        LOGGER.warning(
            "huggingface_hub is not installed; cannot download models from %s", repo_id
        )
        return []

    downloaded: list[str] = []
    for filename in missing:
        try:
            cached = hf_hub_download(
                repo_id=repo_id, filename=filename, repo_type="model"
            )
        except Exception as exc:  # offline, private repo, missing file, ...
            LOGGER.warning(
                "Could not download %s from Hugging Face Hub repo %s: %s",
                filename,
                repo_id,
                exc,
            )
            continue
        target = models_dir / filename
        if Path(cached).resolve() != target.resolve():
            shutil.copy2(cached, target)
        downloaded.append(filename)
    return downloaded


def download_artifacts_from_hub(
    repo_id: str,
    models_dir: Path,
    reports_dir: Path,
    *,
    token: str | None = None,
    overwrite: bool = False,
) -> list[str]:
    """Restore models (root files) and reports (``reports/`` folder) from Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = normalize_repo_id(repo_id)
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="model", token=token)
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    for filename in files:
        if filename in DEFAULT_FILES:
            target = models_dir / filename
        elif filename.startswith("reports/"):
            relative = filename[len("reports/"):]
            if (
                not relative
                or relative.startswith("logs/")
                or relative.endswith("split_manifest.csv")
            ):
                continue
            target = reports_dir / relative
        else:
            continue

        if target.exists() and not overwrite:
            continue
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            token=token,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if Path(cached).resolve() != target.resolve():
            shutil.copy2(cached, target)
        downloaded.append(str(target))
    return downloaded


def upload_artifacts_to_hub(
    repo_id: str,
    models_dir: Path,
    reports_dir: Path,
    *,
    token: str | None = None,
    commit_message: str = "Sync RiceVision BD models and reports",
) -> list[str]:
    """Upload trained weights (root files) and reports to a HF model repo."""
    from huggingface_hub import HfApi

    repo_id = normalize_repo_id(repo_id)
    api = HfApi(token=token)
    try:
        api.whoami(token=token)
    except Exception as exc:
        raise RuntimeError(
            "Hugging Face authentication missing/invalid. Run "
            "`from huggingface_hub import login; login()` in a notebook cell "
            "(or set HF_TOKEN) and try again."
        ) from exc
    api.create_repo(
        repo_id=repo_id, repo_type="model", exist_ok=True, token=token
    )

    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    staging = Path(tempfile.mkdtemp(prefix="rv_hub_upload_"))
    try:
        (staging / "reports").mkdir()
        staged: list[str] = []
        if models_dir.exists():
            for path in sorted(models_dir.iterdir()):
                if path.is_file() and (
                    path.suffix == ".keras" or path.name == "class_names.json"
                ):
                    shutil.copy2(path, staging / path.name)
                    staged.append(str(path))
        if reports_dir.exists():
            for path in sorted(reports_dir.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(reports_dir)
                if any(
                    part in {"logs", "cache", "__pycache__"} for part in relative.parts
                ):
                    continue
                if relative.name == "split_manifest.csv":
                    continue
                destination = staging / "reports" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                staged.append(str(path))
        if not staged:
            LOGGER.warning("No model/report files found to upload to %s", repo_id)
            return []
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(staging),
            commit_message=commit_message,
            token=token,
        )
        return staged
    finally:
        shutil.rmtree(staging, ignore_errors=True)
