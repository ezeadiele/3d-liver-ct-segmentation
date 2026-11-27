"""Command-line entry point.

Examples
--------
    python -m liverseg train --arch unet --data-dir ./data --download
    python -m liverseg train --arch segresnet --epochs 100
    python -m liverseg evaluate --arch unet
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from monai.utils import set_determinism

from liverseg.config import ARCHITECTURES, Config
from liverseg.data import build_loaders
from liverseg.engine import Trainer, evaluate
from liverseg.model import build_network

log = logging.getLogger("liverseg")


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--arch", choices=ARCHITECTURES, default="unet")
    common.add_argument("--data-dir", type=Path, default=Config.data_dir,
                        help="Where Task03_Liver lives (or will be downloaded to).")
    common.add_argument("--output-dir", type=Path, default=Config.output_dir,
                        help="Root folder for checkpoints, plots and predictions.")
    common.add_argument("--download", action="store_true",
                        help="Download the dataset (~26 GB archive) if it is missing.")
    common.add_argument("--roi-size", type=int, nargs=3, default=Config.roi_size,
                        metavar=("H", "W", "D"), help="Patch / sliding-window size.")
    common.add_argument("--cache-rate", type=float, default=Config.cache_rate,
                        help="Fraction of each split to keep preprocessed in RAM.")
    common.add_argument("--cache-workers", type=int, default=Config.cache_workers)
    common.add_argument("--loader-workers", type=int, default=Config.loader_workers)
    common.add_argument("--seed", type=int, default=Config.seed)
    common.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")

    parser = argparse.ArgumentParser(
        prog="liverseg", description="3D CT liver segmentation (MONAI + PyTorch)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", parents=[common], help="Train, then evaluate on the test split.")
    train.add_argument("--epochs", type=int, default=Config.epochs)
    train.add_argument("--lr", type=float, default=Config.lr)
    train.add_argument("--no-resume", action="store_true",
                       help="Ignore any existing checkpoint and start from scratch.")
    train.add_argument("--skip-test", action="store_true",
                       help="Do not run test-set evaluation after training.")

    ev = sub.add_parser("evaluate", parents=[common], help="Evaluate saved weights on the test split.")
    ev.add_argument("--weights", type=Path, default=None,
                    help="Path to a .pth state dict (default: <output-dir>/<arch>/best_model.pth).")
    ev.add_argument("--no-images", action="store_true", help="Skip saving slice images.")
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    kwargs = dict(
        arch=args.arch,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        download=args.download,
        roi_size=tuple(args.roi_size),
        cache_rate=args.cache_rate,
        cache_workers=args.cache_workers,
        loader_workers=args.loader_workers,
        seed=args.seed,
        amp=not args.no_amp,
    )
    if args.command == "train":
        kwargs.update(epochs=args.epochs, lr=args.lr, resume=not args.no_resume)
    return Config(**kwargs)


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = _config_from_args(args)
    set_determinism(seed=cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s | arch: %s | output: %s", device, cfg.arch, cfg.run_dir)

    loaders = build_loaders(cfg, include_train=args.command == "train")
    model = build_network(cfg.arch).to(device)

    if args.command == "train":
        best = Trainer(model, cfg, device).fit(loaders.train, loaders.val)
        log.info("Training finished. Best validation Dice: %.4f", best)
        if not args.skip_test:
            evaluate(model, loaders.test, cfg, device)
    else:
        evaluate(model, loaders.test, cfg, device,
                 weights=args.weights, save_images=not args.no_images)


if __name__ == "__main__":
    main()
