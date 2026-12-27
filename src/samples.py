"""Export built-in app sample images from the deterministic test split."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

from .config import SAMPLES_DIR, SEED

SAMPLE_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def export_app_samples(
    test_df: pd.DataFrame,
    class_names: list[str],
    samples_dir: Path = SAMPLES_DIR,
    count: int = 8,
    seed: int = SEED,
) -> list[dict]:
    """Copy a balanced set of test-set images into the app's samples folder.

    Images are re-saved as real JPEG files because part of the original
    dataset uses ``.jpg`` filenames for PNG (RGBA) content.
    """
    samples_dir = Path(samples_dir)
    if samples_dir.exists():
        for path in samples_dir.iterdir():
            if path.is_file() and (
                path.suffix.lower() in SAMPLE_IMAGE_EXTS or path.name == "samples.json"
            ):
                path.unlink()
    samples_dir.mkdir(parents=True, exist_ok=True)

    if not class_names:
        return []
    if count >= len(class_names):
        chosen = list(class_names)
    elif count == 1:
        chosen = [class_names[0]]
    else:
        indices = sorted(
            {round(i * (len(class_names) - 1) / (count - 1)) for i in range(count)}
        )
        chosen = [class_names[i] for i in indices]

    entries = []
    for index, class_name in enumerate(chosen, start=1):
        subset = test_df[test_df["class_name"] == class_name].sort_values("path")
        if subset.empty:
            continue
        source = Path(str(subset.iloc[(index - 1) % len(subset)]["path"]))
        target_name = f"sample_{index:02d}.jpg"
        with Image.open(source) as image:
            image.convert("RGB").save(
                samples_dir / target_name, format="JPEG", quality=90, optimize=True
            )
        entries.append({"file": target_name, "class_name": class_name})

    (samples_dir / "samples.json").write_text(json.dumps(entries, indent=2))
    return entries
