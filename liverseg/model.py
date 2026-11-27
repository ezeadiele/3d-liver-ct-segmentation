"""Network, loss, optimiser, scheduler and metric factories."""

from __future__ import annotations

import torch
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.layers import Norm
from monai.networks.nets import SegResNet, UNet
from torch import nn

from liverseg.config import Config


def build_network(arch: str) -> nn.Module:
    """Single-channel-in, single-logit-out 3D segmentation network."""
    if arch == "unet":
        return UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm=Norm.BATCH,
        )
    if arch == "segresnet":
        return SegResNet(
            spatial_dims=3,
            init_filters=16,
            in_channels=1,
            out_channels=1,
            dropout_prob=0.0,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )
    raise ValueError(f"Unknown architecture: {arch!r}")


def build_loss() -> DiceCELoss:
    # Sigmoid activation because the output is a single binary-mask logit.
    return DiceCELoss(sigmoid=True, squared_pred=True, lambda_dice=1.0, lambda_ce=1.0)


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor,
        patience=cfg.lr_patience, min_lr=cfg.min_lr,
    )


def build_dice_metric() -> DiceMetric:
    # With a single output channel the "background" channel *is* the liver,
    # so it must be included (MONAI would otherwise ignore the flag anyway).
    return DiceMetric(include_background=True, reduction="mean")


def binarize(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Convert raw logits to a {0, 1} mask."""
    return (torch.sigmoid(logits) > threshold).float()
