"""Plotting helpers for training curves and qualitative predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: safe on clusters without a display
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402


def plot_history(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation", linestyle="--")
    axes[0].set_title("Total loss (Dice + CE)")

    axes[1].plot(epochs, history["train_dice_loss"], label="Train")
    axes[1].plot(epochs, history["val_dice_loss"], label="Validation", linestyle="--")
    axes[1].set_title("Dice loss component")

    axes[2].plot(epochs, history["val_dice"], label="Validation Dice", color="purple")
    axes[2].set_title("Validation Dice score (thresholded)")
    axes[2].set_ylim(0, 1)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_mid_slice(
    image: torch.Tensor, label: torch.Tensor, pred: torch.Tensor,
    out_path: Path, title: str,
) -> None:
    """Save the middle axial slice: image, ground truth overlay, prediction overlay.

    Tensors are channel-first ``(C, H, W, D)``.
    """
    z = image.shape[-1] // 2
    img = image[0, :, :, z].detach().cpu().numpy()
    gt = label[0, :, :, z].detach().cpu().numpy()
    pr = pred[0, :, :, z].detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [("Image", None, None), ("Ground truth", gt, "Reds"), ("Prediction", pr, "Blues")]
    for ax, (name, overlay, cmap) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay, cmap=cmap, alpha=0.4)
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(f"{title} — mid axial slice (z={z})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
