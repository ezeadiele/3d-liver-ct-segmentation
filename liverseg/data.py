"""Dataset loading and train / validation / test splitting.

The Medical Segmentation Decathlon only ships labels for its training set, so
MONAI's ``DecathlonDataset`` carves a "validation" section out of it. That
validation section is split again, 50/50, into our validation and held-out
test sets. Shuffling uses a local RNG seeded from the config so splits are
reproducible and do not disturb global random state.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from monai.apps import DecathlonDataset
from monai.data import CacheDataset, DataLoader

from liverseg.config import Config
from liverseg.transforms import eval_transforms, train_transforms

log = logging.getLogger(__name__)

TASK = "Task03_Liver"


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader


def split_records(cfg: Config) -> tuple[list, list, list]:
    """Return (train, val, test) lists of ``{"image": path, "label": path}`` dicts."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    def section(name: str) -> list:
        ds = DecathlonDataset(
            root_dir=str(cfg.data_dir),
            task=TASK,
            section=name,
            transform=None,
            download=cfg.download,
            cache_num=0,
        )
        return list(ds.data)

    train = section("training")
    holdout = section("validation")

    rng = random.Random(cfg.seed)
    rng.shuffle(train)
    rng.shuffle(holdout)

    mid = len(holdout) // 2
    val, test = holdout[:mid], holdout[mid:]
    log.info(
        "Cases: %d total | train %d | val %d | test %d",
        len(train) + len(holdout), len(train), len(val), len(test),
    )
    return train, val, test


def build_loaders(cfg: Config, include_train: bool = True) -> Loaders:
    train_files, val_files, test_files = split_records(cfg)
    train_tf, eval_tf = train_transforms(cfg), eval_transforms(cfg)

    def cached(files: list, transform) -> CacheDataset:
        return CacheDataset(
            data=files, transform=transform,
            cache_rate=cfg.cache_rate, num_workers=cfg.cache_workers,
        )

    def loader(ds, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds, batch_size=1, shuffle=shuffle,
            num_workers=cfg.loader_workers, pin_memory=True,
        )

    # Skip caching the (large) training set when only evaluating.
    train_ds = cached(train_files, train_tf) if include_train else []
    return Loaders(
        train=loader(train_ds, shuffle=True),
        val=loader(cached(val_files, eval_tf), shuffle=False),
        test=loader(cached(test_files, eval_tf), shuffle=False),
    )
