"""Central configuration for the liver segmentation pipeline.

Every tunable value lives here so that patch size, spacing, intensity window,
and training hyperparameters are defined exactly once.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

ARCHITECTURES = ("unet", "segresnet")


@dataclass
class Config:
    # --- Paths -------------------------------------------------------------
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    download: bool = False

    # --- Model ---------------------------------------------------------------
    arch: str = "unet"

    # --- Preprocessing -------------------------------------------------------
    roi_size: Tuple[int, int, int] = (192, 192, 64)
    pixdim: Tuple[float, float, float] = (1.5, 1.5, 2.0)
    hu_window: Tuple[float, float] = (-100.0, 400.0)
    num_samples: int = 4  # random patches drawn per volume per training step

    # --- Data ----------------------------------------------------------------
    seed: int = 42
    cache_rate: float = 1.0
    cache_workers: int = 4
    loader_workers: int = 0

    # --- Optimisation --------------------------------------------------------
    epochs: int = 150
    lr: float = 1e-4
    min_lr: float = 1e-6
    lr_patience: int = 10
    lr_factor: float = 0.5
    sw_batch_size: int = 2
    amp: bool = True
    resume: bool = True

    # --- Artefact file names -------------------------------------------------
    best_model_name: str = "best_model.pth"
    checkpoint_name: str = "checkpoint.pth"

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        self.roi_size = tuple(int(v) for v in self.roi_size)
        if self.arch not in ARCHITECTURES:
            raise ValueError(f"arch must be one of {ARCHITECTURES}, got {self.arch!r}")
        if len(self.roi_size) != 3:
            raise ValueError("roi_size must have exactly three dimensions")

    @property
    def run_dir(self) -> Path:
        """Per-architecture output folder, so U-Net and SegResNet runs never collide."""
        return self.output_dir / self.arch

    @property
    def best_model_path(self) -> Path:
        return self.run_dir / self.best_model_name

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / self.checkpoint_name

    def to_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["output_dir"] = str(self.output_dir)
        return d
