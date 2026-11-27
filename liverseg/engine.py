"""Training loop, validation, checkpointing, and test-set evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from torch import nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from liverseg.config import Config
from liverseg.model import (
    binarize,
    build_dice_metric,
    build_loss,
    build_optimizer,
    build_scheduler,
)
from liverseg.visualize import plot_history, save_mid_slice

log = logging.getLogger(__name__)

HISTORY_KEYS = ("train_loss", "train_dice_loss", "val_loss", "val_dice_loss", "val_dice")


def _amp_enabled(cfg: Config, device: torch.device) -> bool:
    return cfg.amp and device.type == "cuda"


def _predict(model: nn.Module, images: torch.Tensor, cfg: Config, use_amp: bool) -> torch.Tensor:
    """Sliding-window inference over a full volume; returns float32 logits."""
    with autocast(device_type="cuda", enabled=use_amp):
        logits = sliding_window_inference(images, cfg.roi_size, cfg.sw_batch_size, model)
    return logits.float()


class Trainer:
    def __init__(self, model: nn.Module, cfg: Config, device: torch.device):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.use_amp = _amp_enabled(cfg, device)

        self.loss_fn = build_loss()
        self.optimizer = build_optimizer(model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg)
        self.scaler = GradScaler("cuda", enabled=self.use_amp)
        self.dice_metric = build_dice_metric()

        self.history: dict[str, list[float]] = {k: [] for k in HISTORY_KEYS}
        self.start_epoch = 0
        self.best_dice = -1.0

        cfg.run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ state
    def save_checkpoint(self, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_dice": self.best_dice,
            "history": self.history,
            "config": self.cfg.to_dict(),
        }
        # Write to a temp file then rename, so a timeout mid-write can't corrupt it.
        tmp = self.cfg.checkpoint_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(self.cfg.checkpoint_path)

    def load_checkpoint(self) -> bool:
        path = self.cfg.checkpoint_path
        if not (self.cfg.resume and path.exists()):
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.best_dice = state["best_dice"]
        self.history = state["history"]
        self.start_epoch = state["epoch"] + 1
        log.info("Resumed from %s at epoch %d (best Dice %.4f)",
                 path, self.start_epoch + 1, self.best_dice)
        return True

    # ----------------------------------------------------------------- phases
    def train_one_epoch(self, loader, epoch: int) -> tuple[float, float]:
        self.model.train()
        total, dice_part = 0.0, 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch + 1} train", leave=False):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)

            # Scale the loss to avoid FP16 gradient underflow.
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            with torch.no_grad():
                total += loss.item()
                dice_part += self.loss_fn.dice(outputs.float(), labels).item()

        n = max(len(loader), 1)
        return total / n, dice_part / n

    @torch.no_grad()
    def validate(self, loader) -> tuple[float, float, float]:
        self.model.eval()
        total, dice_part = 0.0, 0.0
        for batch in tqdm(loader, desc="Validate", leave=False):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            logits = _predict(self.model, images, self.cfg, self.use_amp)

            total += self.loss_fn(logits, labels).item()
            dice_part += self.loss_fn.dice(logits, labels).item()
            preds = [binarize(x) for x in decollate_batch(logits)]
            self.dice_metric(y_pred=preds, y=decollate_batch(labels))

        dice = self.dice_metric.aggregate().item()
        self.dice_metric.reset()
        n = max(len(loader), 1)
        return total / n, dice_part / n, dice

    # ------------------------------------------------------------------- main
    def fit(self, train_loader, val_loader) -> float:
        self.load_checkpoint()
        if self.start_epoch >= self.cfg.epochs:
            log.info("Checkpoint already reached %d epochs; nothing to train.", self.cfg.epochs)
            return self.best_dice

        for epoch in range(self.start_epoch, self.cfg.epochs):
            train_loss, train_dice_loss = self.train_one_epoch(train_loader, epoch)
            val_loss, val_dice_loss, val_dice = self.validate(val_loader)

            for key, value in zip(
                HISTORY_KEYS, (train_loss, train_dice_loss, val_loss, val_dice_loss, val_dice)
            ):
                self.history[key].append(value)

            self.scheduler.step(val_loss)
            lr = self.optimizer.param_groups[0]["lr"]
            log.info(
                "Epoch %3d/%d | train %.4f | val %.4f | val Dice %.4f | lr %.1e",
                epoch + 1, self.cfg.epochs, train_loss, val_loss, val_dice, lr,
            )

            if val_dice > self.best_dice:
                self.best_dice = val_dice
                torch.save(self.model.state_dict(), self.cfg.best_model_path)
                log.info("  new best model saved (Dice %.4f)", val_dice)

            plot_history(self.history, self.cfg.run_dir / "training_metrics.png")
            self.save_checkpoint(epoch)

        with open(self.cfg.run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        return self.best_dice


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, cfg: Config, device: torch.device,
    weights: Path | None = None, save_images: bool = True,
) -> float:
    """Compute mean Dice on ``loader`` and optionally save per-case slice images."""
    weights = Path(weights) if weights else cfg.best_model_path
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()

    use_amp = _amp_enabled(cfg, device)
    metric = build_dice_metric()
    out_dir = cfg.run_dir / "inference_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_case = []
    for idx, batch in enumerate(tqdm(loader, desc="Test")):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        preds = [binarize(x) for x in decollate_batch(_predict(model, images, cfg, use_amp))]
        case_dice = metric(y_pred=preds, y=decollate_batch(labels)).mean().item()
        per_case.append(case_dice)

        if save_images:
            save_mid_slice(
                images[0], labels[0], preds[0],
                out_dir / f"case_{idx:03d}.png",
                title=f"Case {idx} (Dice {case_dice:.3f})",
            )

    mean_dice = metric.aggregate().item()
    metric.reset()

    with open(cfg.run_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump({"weights": str(weights), "mean_dice": mean_dice, "per_case_dice": per_case},
                  f, indent=2)
    log.info("Test Dice: %.4f over %d cases", mean_dice, len(per_case))
    return mean_dice
