"""Preprocessing and augmentation pipelines."""

from __future__ import annotations

import torch
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapLabelValued,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from liverseg.config import Config

KEYS = ("image", "label")


def _base_transforms(cfg: Config) -> list:
    """Deterministic steps shared by training and evaluation."""
    a_min, a_max = cfg.hu_window
    return [
        LoadImaged(keys=KEYS),
        EnsureChannelFirstd(keys=KEYS),
        # Merge tumour (2) into liver (1) -> binary liver mask.
        MapLabelValued(keys=["label"], orig_labels=[0, 1, 2], target_labels=[0, 1, 1]),
        # Resample to a common (anisotropic) voxel spacing.
        Spacingd(keys=KEYS, pixdim=cfg.pixdim, mode=("bilinear", "nearest")),
        Orientationd(keys=KEYS, axcodes="RAS"),
        # Clip to a liver soft-tissue HU window and rescale to [0, 1].
        ScaleIntensityRanged(
            keys=["image"], a_min=a_min, a_max=a_max, b_min=0.0, b_max=1.0, clip=True
        ),
        # Drop empty air around the body to save memory.
        CropForegroundd(keys=KEYS, source_key="image"),
        # Guarantee every volume is at least one patch in size.
        SpatialPadd(keys=KEYS, spatial_size=cfg.roi_size),
    ]


def train_transforms(cfg: Config) -> Compose:
    return Compose(
        _base_transforms(cfg)
        + [
            # Balanced foreground/background patch sampling.
            RandCropByPosNegLabeld(
                keys=KEYS,
                label_key="label",
                spatial_size=cfg.roi_size,
                pos=1,
                neg=1,
                num_samples=cfg.num_samples,
                image_key="image",
                image_threshold=0,
            ),
            RandFlipd(keys=KEYS, spatial_axis=0, prob=0.5),
            RandFlipd(keys=KEYS, spatial_axis=1, prob=0.5),
            RandFlipd(keys=KEYS, spatial_axis=2, prob=0.5),
            RandRotate90d(keys=KEYS, prob=0.1, max_k=3),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            EnsureTyped(keys=KEYS, dtype=torch.float32),
        ]
    )


def eval_transforms(cfg: Config) -> Compose:
    return Compose(_base_transforms(cfg) + [EnsureTyped(keys=KEYS, dtype=torch.float32)])
