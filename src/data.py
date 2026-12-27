"""Dataset discovery, stratified splitting and tf.data pipelines."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import (
    BATCH_SIZE,
    CACHE_DIR,
    DATA_DIR,
    IMAGE_SIZE,
    NUM_CLASSES,
    ORIGINAL_DIR,
    SEED,
    TEST_FRAC,
    TRAIN_FRAC,
    VAL_FRAC,
)
from .preprocess import build_augmentation, preprocess_tensor

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def find_original_dir(start: Path | None = None) -> Path:
    """Locate the folder that contains the 38 class subfolders.

    Handles both ``data/Original/<class>/*.jpg`` and a nested archive layout
    such as ``data/Original/Original/<class>/*.jpg``.
    """
    if start is not None:
        roots = [Path(start)]
    elif ORIGINAL_DIR.exists():
        roots = [ORIGINAL_DIR, DATA_DIR]
    else:
        roots = [DATA_DIR]

    for base in roots:
        if not base.exists():
            continue
        for root, dirs, _ in os.walk(base):
            root_path = Path(root)
            class_dirs = []
            for d in sorted(dirs):
                if d.startswith(".") or d.lower() == "cache":
                    continue
                try:
                    if any(
                        p.is_file() and p.suffix.lower() in IMAGE_EXTS
                        for p in (root_path / d).iterdir()
                    ):
                        class_dirs.append(d)
                except OSError:
                    continue
            if len(class_dirs) >= NUM_CLASSES:
                return root_path
    raise FileNotFoundError(
        f"Could not find {NUM_CLASSES} class folders with images under {roots}. "
        "Download and extract Original.zip from Mendeley Data first."
    )


def load_dataset_df(original_dir: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Scan the original image set into a DataFrame with class names + labels."""
    original_dir = Path(original_dir) if original_dir is not None else find_original_dir()
    class_names = []
    for path in sorted(original_dir.iterdir()):
        if not path.is_dir() or path.name.startswith(".") or path.name.lower() == "cache":
            continue
        if any(
            img.is_file() and img.suffix.lower() in IMAGE_EXTS
            for img in path.iterdir()
        ):
            class_names.append(path.name)
    rows = []
    for class_name in class_names:
        class_dir = original_dir / class_name
        for img in sorted(class_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                rows.append({"path": str(img), "class_name": class_name})
    df = pd.DataFrame(rows)
    label_map = {name: i for i, name in enumerate(class_names)}
    df["label"] = df["class_name"].map(label_map).astype(int)
    return df, class_names


def create_splits(
    df: pd.DataFrame,
    seed: int = SEED,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> pd.DataFrame:
    """Stratified 70/15/15 train/val/test split with a fixed seed.

    Test set is kept untouched for final evaluation only.
    """
    train_df, temp_df = train_test_split(
        df, test_size=1 - train_frac, stratify=df["label"], random_state=seed
    )
    val_ratio = val_frac / (1 - train_frac)
    val_df, test_df = train_test_split(
        temp_df, test_size=1 - val_ratio, stratify=temp_df["label"], random_state=seed
    )
    split_col = pd.Series("test", index=df.index)
    split_col.loc[train_df.index] = "train"
    split_col.loc[val_df.index] = "val"
    out = df.copy()
    out["split"] = split_col.reindex(df.index).values
    return out


def get_split_df(splits_df: pd.DataFrame, split: str) -> pd.DataFrame:
    return splits_df[splits_df["split"] == split].reset_index(drop=True)


def stratified_subset(df: pd.DataFrame, frac: float, seed: int = SEED) -> pd.DataFrame:
    """Stratified fraction of a split, used for quick CPU tuning experiments."""
    parts = []
    for _, group in df.groupby("label", sort=True):
        n = max(1, int(round(len(group) * frac)))
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts).sort_index().reset_index(drop=True)


def make_dataset(
    df: pd.DataFrame,
    model_name: str,
    *,
    split: str = "eval",
    training: bool = False,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    augment: bool = True,
    seed: int = SEED,
    cache: bool = True,
    cache_dir: Path | None = CACHE_DIR,
    shuffle_buffer: int = 1000,
) -> tf.data.Dataset:
    """Build a tf.data pipeline with decode/resize, augmentation, preprocessing.

    The resized uint8 images are cached on disk (shared between both models)
    before model-specific preprocessing and shuffling, so epochs are fast and
    memory stays modest on CPU-only machines.
    """
    paths = df["path"].astype(str).to_numpy()
    labels = df["label"].astype(np.int32).to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode_and_resize(path, label):
        raw = tf.io.read_file(path)
        # Some files use a .jpg extension but are actually PNG (RGBA), so
        # decode by content rather than extension.
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(
            image, [image_size, image_size], method=tf.image.ResizeMethod.BILINEAR
        )
        return tf.cast(image, tf.uint8), label

    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)

    if cache and cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{split}_{image_size}_{len(df)}_{seed}.cache"
        ds = ds.cache(str(cache_path))

    if training:
        ds = ds.shuffle(
            buffer_size=min(shuffle_buffer, max(1, len(df))),
            seed=seed,
            reshuffle_each_iteration=True,
        )
        if augment:
            augmenter = build_augmentation(seed=seed)
            ds = ds.map(
                lambda x, y: (augmenter(tf.cast(x, tf.float32), training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        else:
            ds = ds.map(
                lambda x, y: (tf.cast(x, tf.float32), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
    else:
        ds = ds.map(
            lambda x, y: (tf.cast(x, tf.float32), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.map(
        lambda x, y: (preprocess_tensor(model_name, x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
