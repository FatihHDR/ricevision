"""Shared runtime setup for the RiceVision notebooks.

Works in three environments:
- local machine (python + dataset in ``data/``),
- Google Colab / VS Code Google Colab extension (remote runtime, no local files),
- Google Drive persistence is optional; Hugging Face Dataset/Hub is the
  recommended source of truth when working from a remote Colab runtime.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DEFAULT_CONFIG = {
    "repo_url": "",
    "hf_dataset_repo": "",
    "hf_models_repo": "",
    "use_google_drive": False,
}


def normalize_hf_repo(value: str | None) -> str:
    """Accept ``user/repo``, ``datasets/user/repo`` or a full Hugging Face URL."""
    value = (value or "").strip()
    if value.startswith("https://huggingface.co/"):
        value = value[len("https://huggingface.co/"):]
    for prefix in ("datasets/", "models/", "spaces/"):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return value.strip("/")


def load_notebook_config(project_dir: Path) -> dict:
    config = dict(DEFAULT_CONFIG)
    path = Path(project_dir) / "notebooks" / "notebook_config.json"
    if path.exists():
        try:
            stored = json.loads(path.read_text())
            if isinstance(stored, dict):
                config.update(stored)
        except json.JSONDecodeError:
            print(f"Warning: could not parse {path}; using default notebook config.")
    return config


def _write_config(project_dir: Path, config: dict) -> None:
    path = Path(project_dir) / "notebooks" / "notebook_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: config.get(key, DEFAULT_CONFIG[key]) for key in DEFAULT_CONFIG}
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _ensure_huggingface_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
        return
    except ImportError:
        print("Installing huggingface_hub (small library, does not touch TensorFlow) ...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"],
            check=True,
        )


def _has_original(data_dir: Path) -> bool:
    """Check for the 38 class folders with images, at the root or nested (depth <= 3)."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return False

    def is_original_root(candidate: Path) -> bool:
        try:
            class_dirs = [
                p for p in candidate.iterdir()
                if p.is_dir() and not p.name.startswith(".") and p.name.lower() != "cache"
            ]
            if len(class_dirs) < 38:
                return False
            with_image = 0
            for directory in class_dirs:
                for item in directory.iterdir():
                    if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        with_image += 1
                        break
            return with_image >= 38
        except OSError:
            return False

    if is_original_root(data_dir) or is_original_root(data_dir / "Original"):
        return True

    for root, dirs, _ in os.walk(data_dir):
        current = Path(root)
        depth = len(current.relative_to(data_dir).parts)
        if depth >= 3:
            dirs[:] = []
            continue
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".")
            and d.lower() not in {"cache", "checkpoints", "models", "reports"}
        ]
        if current == data_dir:
            continue
        if is_original_root(current):
            return True
    return False


def restore_from_drive(project_dir: Path, drive_root: Path | None) -> None:
    """Copy missing models/reports saved on Drive into the working project."""
    if not drive_root:
        return
    for sub in ("models", "reports"):
        source_dir = Path(drive_root) / sub
        target_dir = Path(project_dir) / sub
        if not source_dir.exists():
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in source_dir.rglob("*"):
            if not path.is_file():
                continue
            target = target_dir / path.relative_to(source_dir)
            if not target.exists() or path.stat().st_mtime > target.stat().st_mtime:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)


def restore_from_hub(project_dir: Path, hf_models_repo: str) -> None:
    """Restore missing model weights/reports from a Hugging Face model repo."""
    if not hf_models_repo:
        return
    _ensure_huggingface_hub()
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    from src.hub import download_artifacts_from_hub

    try:
        downloaded = download_artifacts_from_hub(
            hf_models_repo,
            Path(project_dir) / "models",
            Path(project_dir) / "reports",
        )
    except Exception as exc:
        print(f"HF Hub restore skipped for {hf_models_repo}: {exc}")
        return
    if downloaded:
        print(
            f"Restored {len(downloaded)} file(s) from Hugging Face Hub repo {hf_models_repo}"
        )


def ensure_data_dir(
    project_dir: Path, drive_root: Path | None, hf_dataset_repo: str = ""
) -> Path:
    """Locate or download the dataset, preferring fast local disk."""
    local_data = Path(project_dir) / "data"
    if _has_original(local_data):
        return local_data

    env_data = os.environ.get("RICEVISION_DATA_DIR")
    if env_data and _has_original(Path(env_data)):
        return Path(env_data)

    if hf_dataset_repo:
        print(f"Dataset: downloading from Hugging Face dataset repo {hf_dataset_repo} ...")
        _ensure_huggingface_hub()
        from huggingface_hub import hf_hub_download, snapshot_download

        zip_path = None
        try:
            zip_path = hf_hub_download(
                repo_id=hf_dataset_repo, filename="Original.zip", repo_type="dataset"
            )
        except Exception as exc:
            print(f"Could not download Original.zip from {hf_dataset_repo}: {exc}")

        if zip_path:
            local_data.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {zip_path} to {local_data} ...")
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(local_data)
            if _has_original(local_data):
                return local_data

        try:
            snapshot = Path(
                snapshot_download(
                    repo_id=hf_dataset_repo,
                    repo_type="dataset",
                    allow_patterns=["Original/**", "**/Original/**"],
                )
            )
            if _has_original(snapshot):
                print("Dataset ready at Hugging Face snapshot:", snapshot)
                return snapshot
        except Exception as exc:
            print(f"Could not download extracted files from {hf_dataset_repo}: {exc}")

        # Layout with the 38 class folders directly at the repository root.
        try:
            snapshot = Path(
                snapshot_download(
                    repo_id=hf_dataset_repo,
                    repo_type="dataset",
                    allow_patterns=[
                        "*.jpg", "*.jpeg", "*.png",
                        "*/*.jpg", "*/*.jpeg", "*/*.png",
                    ],
                )
            )
            if _has_original(snapshot):
                print("Dataset ready at Hugging Face snapshot:", snapshot)
                return snapshot
        except Exception as exc:
            print(f"Could not download root image folders from {hf_dataset_repo}: {exc}")

    if drive_root:
        drive_data = Path(drive_root) / "data"
        if _has_original(drive_data):
            return drive_data
        for zip_candidate in (
            Path(drive_root) / "Original.zip",
            Path(drive_root) / "data" / "Original.zip",
        ):
            if zip_candidate.exists():
                local_data.mkdir(parents=True, exist_ok=True)
                print(f"Extracting {zip_candidate} to {local_data} ...")
                with zipfile.ZipFile(zip_candidate) as archive:
                    archive.extractall(local_data)
                if _has_original(local_data):
                    return local_data

    raise FileNotFoundError(
        "Original dataset not found. Options:\n"
        "  1. Put Original.zip on a Hugging Face dataset repo and set `hf_dataset_repo` "
        "in notebooks/notebook_config.json (recommended for Colab / VS Code Colab).\n"
        "  2. Local only: extract Original.zip to "
        f"{Path(project_dir) / 'data' / 'Original'}/.\n"
        "  3. Google Drive (browser Colab): upload to MyDrive/ricevision/Original.zip "
        "and set use_google_drive = true.\n"
        "Download Original.zip from https://data.mendeley.com/datasets/2fgv99854n/1"
    )


def prepare(
    project_dir: Path,
    in_colab: bool = False,
    repo_url: str = "",
    hf_dataset_repo: str = "",
    hf_models_repo: str = "",
    use_google_drive: bool = False,
) -> dict:
    """Set environment paths and restore/download dataset and artifacts."""
    project_dir = Path(project_dir).resolve()
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    config = load_notebook_config(project_dir)
    explicit: dict = {}
    if repo_url:
        explicit["repo_url"] = repo_url
    if hf_dataset_repo:
        explicit["hf_dataset_repo"] = normalize_hf_repo(hf_dataset_repo)
    if hf_models_repo:
        explicit["hf_models_repo"] = normalize_hf_repo(hf_models_repo)
    if use_google_drive:
        explicit["use_google_drive"] = True
    if explicit:
        config.update(explicit)
        _write_config(project_dir, config)
        print("Saved effective settings to notebooks/notebook_config.json")

    config["hf_dataset_repo"] = normalize_hf_repo(config.get("hf_dataset_repo"))
    config["hf_models_repo"] = normalize_hf_repo(config.get("hf_models_repo"))
    use_drive = bool(config.get("use_google_drive", False)) and bool(in_colab)
    drive_root = Path("/content/drive/MyDrive/ricevision") if use_drive else None
    if drive_root:
        drive_root.mkdir(parents=True, exist_ok=True)

    if config["hf_models_repo"]:
        restore_from_hub(project_dir, config["hf_models_repo"])
    restore_from_drive(project_dir, drive_root)

    data_dir = ensure_data_dir(project_dir, drive_root, config["hf_dataset_repo"])
    models_dir = project_dir / "models"
    reports_dir = project_dir / "reports"
    figures_dir = reports_dir / "figures"
    samples_dir = project_dir / "app" / "samples"
    checkpoints_dir = (
        drive_root / "checkpoints" if drive_root else project_dir / "checkpoints"
    )

    for directory in (
        data_dir,
        models_dir,
        reports_dir,
        figures_dir,
        samples_dir,
        checkpoints_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    os.environ["RICEVISION_ROOT"] = str(project_dir)
    os.environ["RICEVISION_DATA_DIR"] = str(data_dir)
    os.environ["RICEVISION_MODELS_DIR"] = str(models_dir)
    os.environ["RICEVISION_REPORTS_DIR"] = str(reports_dir)

    print(f"Dataset source: {data_dir}")
    print(
        "Persistence:",
        f"HF Hub {config['hf_models_repo']} (sync)"
        if config["hf_models_repo"]
        else (f"Google Drive {drive_root}" if drive_root else "none (runtime only)"),
    )

    return {
        "project_dir": project_dir,
        "drive_root": drive_root,
        "in_colab": in_colab,
        "data_dir": data_dir,
        "models_dir": models_dir,
        "reports_dir": reports_dir,
        "figures_dir": figures_dir,
        "samples_dir": samples_dir,
        "checkpoints_dir": checkpoints_dir,
        "repo_url": config.get("repo_url", ""),
        "hf_dataset_repo": config["hf_dataset_repo"],
        "hf_models_repo": config["hf_models_repo"],
        "use_google_drive": use_drive,
    }


def sync_to_drive(env: dict) -> list[str]:
    """Persist models and reports to Google Drive (no-op outside Colab)."""
    drive_root = env.get("drive_root")
    if not drive_root:
        return []
    saved: list[str] = []
    for key, subdir in (("models_dir", "models"), ("reports_dir", "reports")):
        source_dir = Path(env[key])
        if not source_dir.exists():
            continue
        destination_root = Path(drive_root) / subdir
        destination_root.mkdir(parents=True, exist_ok=True)
        for path in source_dir.rglob("*"):
            if not path.is_file() or "cache" in path.parts:
                continue
            destination = destination_root / path.relative_to(source_dir)
            if path.resolve() == destination.resolve():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            saved.append(str(destination))
    if saved:
        print(f"Synced {len(saved)} file(s) to Google Drive at {drive_root}")
    return saved


def persist_outputs(env: dict) -> dict:
    """Persist models/reports to the configured Google Drive and/or HF Hub repo."""
    drive_saved = sync_to_drive(env)
    hub_saved: list[str] = []
    repo_id = env.get("hf_models_repo") or ""
    if repo_id:
        _ensure_huggingface_hub()
        from src.hub import upload_artifacts_to_hub

        try:
            hub_saved = upload_artifacts_to_hub(
                repo_id, env["models_dir"], env["reports_dir"]
            )
            print(f"Synced {len(hub_saved)} file(s) to Hugging Face Hub repo {repo_id}")
        except Exception as exc:
            print(
                f"Could not sync outputs to Hugging Face Hub repo {repo_id}: {exc}\n"
                "Authenticate with a write token in this runtime and re-run this cell:\n"
                "    from huggingface_hub import login; login()"
            )
    if not env.get("drive_root") and not repo_id:
        print(
            "Persistence is not configured: outputs stay in this runtime only. "
            "Set hf_models_repo in notebooks/notebook_config.json (recommended) "
            "to restore/sync models and reports via Hugging Face Hub."
        )
    return {"drive": drive_saved, "hub": hub_saved}
