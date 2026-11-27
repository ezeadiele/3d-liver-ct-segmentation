# 3D Liver Segmentation from CT with MONAI and PyTorch

This repository segments the liver in 3D abdominal CT volumes. It covers the whole path from the raw [Medical Segmentation Decathlon](http://medicaldecathlon.com/) **Task03_Liver** data to a trained model, validation Dice scores, and slice images of the predictions. It supports two architectures, a residual **3D U-Net** and **SegResNet**. You choose one with a command-line flag.

<p align="center">
  <img src="docs/images/2D_Slice_Inference_Output.png" alt="CT slice, ground truth and predicted liver mask" width="85%">
</p>

---

## Highlights

- **Two architectures, one codebase.** Switch between `unet` and `segresnet` with `--arch`. Each run writes to its own output folder.
- **Settings defined once.** Patch size, voxel spacing, HU window and hyperparameters all live in one `Config` dataclass ([`liverseg/config.py`](liverseg/config.py)).
- **Reproducible splits.** A seeded shuffle splits the cases into train, validation and a held-out test set. It doesn't touch global random state.
- **Mixed precision** (`torch.amp`) with gradient scaling. It turns on automatically on CUDA.
- **Resumable training.** After every epoch the code atomically saves the model, optimizer, scheduler, AMP scaler and metric history. If a cluster job times out, rerun the same command and training continues from the last epoch.
- **Sliding-window inference.** Full volumes are evaluated patch by patch, and the code saves per-case Dice scores to JSON.
- **Headless plotting.** Plots render without a display, so it runs on compute clusters.

---

## Repository layout

```
liverseg/
├── config.py       # Config dataclass: every tunable value
├── transforms.py   # Preprocessing + augmentation pipelines
├── data.py         # Decathlon loading, train/val/test split, cached loaders
├── model.py        # Network, loss, optimizer, scheduler, metric factories
├── engine.py       # Trainer (fit / validate / checkpoint) and evaluate()
├── visualize.py    # Training curves and mid-slice prediction figures
├── cli.py          # `train` and `evaluate` commands
└── __main__.py     # enables `python -m liverseg`
docs/
├── images/                     # Example outputs
└── original_group_report.pdf   # Report from the original course project
```

---

## Installation

Requires **Python 3.10+**. A CUDA GPU is strongly recommended.

```bash
git clone https://github.com/ezeadiele/3d-liver-ct-segmentation.git
cd 3d-liver-ct-segmentation
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 1. Install the PyTorch build that matches your GPU driver (see pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2. Install the remaining dependencies
pip install -r requirements.txt
```

---

## Quick start

### 1. Train (and download the dataset on the first run)

```bash
python -m liverseg train --arch unet --data-dir ./data --download
```

The first run downloads the Task03_Liver archive (about 26 GB) and extracts it into `--data-dir`. **Plan for about 50 GB of free disk space** to hold both the archive and the extracted data. Later runs find the data already on disk, so you can leave out `--download`.

When training finishes, the best checkpoint is evaluated on the held-out test split automatically. Pass `--skip-test` to turn that off.

### 2. Train SegResNet instead

```bash
python -m liverseg train --arch segresnet --epochs 100
```

### 3. Evaluate saved weights

```bash
python -m liverseg evaluate --arch unet
python -m liverseg evaluate --arch unet --weights path/to/best_model.pth
```

### 4. Resume after an interruption

Rerun the same `train` command. Training continues from `outputs/<arch>/checkpoint.pth`. Pass `--no-resume` to start from scratch.

Run `python -m liverseg train --help` for the full list of options.

---

## Outputs

All outputs go under `outputs/<arch>/`:

| File | Description |
|---|---|
| `best_model.pth` | Weights with the highest validation Dice |
| `checkpoint.pth` | Full training state, saved after every epoch for resuming |
| `training_metrics.png` | Loss curves (total and Dice component) and validation Dice |
| `history.json` | Metric values per epoch |
| `test_results.json` | Mean and per-case Dice on the test split |
| `inference_outputs/case_XXX.png` | Mid-axial slice: image, ground truth, prediction |

Example training curves:

<p align="center">
  <img src="docs/images/Final_Metrics_Graphs.png" alt="Training and validation metrics" width="90%">
</p>

---

## Method

### Data and splits

Task03_Liver provides **131** labelled CT volumes. MONAI's `DecathlonDataset` reserves 20% of them as a validation section. That section is shuffled with a fixed seed and split 50/50 into **validation** and **test** sets. The remaining volumes are the training set.

### Preprocessing

| Step | Setting |
|---|---|
| Label mapping | Tumour (2) merged into liver (1), giving a binary mask |
| Resampling | Voxel spacing 1.5 × 1.5 × 2.0 mm (bilinear for images, nearest for labels) |
| Orientation | RAS |
| Intensity | HU window [-100, 400] clipped and rescaled to [0, 1] |
| Cropping | Foreground crop, then padding to at least the patch size |

### Training augmentation

- Balanced positive/negative patch sampling (`RandCropByPosNegLabeld`, 4 patches per volume)
- Random flips on all three axes, random 90° rotations, random intensity shift

### Training configuration

| | 3D U-Net | SegResNet |
|---|---|---|
| Architecture | channels 16→256, 4 stride-2 levels, 2 residual units, BatchNorm | 16 initial filters, blocks down (1, 2, 2, 4), blocks up (1, 1, 1) |
| Patch / ROI size | 192 × 192 × 64 | 192 × 192 × 64 |
| Loss | Dice + BCE (`DiceCELoss`, sigmoid) | same |
| Optimizer | AdamW, lr 1e-4 | same |
| LR schedule | ReduceLROnPlateau on validation loss (×0.5, patience 10, min 1e-6) | same |
| Default epochs | 150 | 100 recommended |
| Batch size | 1 volume (4 patches) | same |
| Model selection | Best validation Dice | same |

---

## Performance and tuning

**Reference run times** (single NVIDIA RTX 3080, 16 GB):

- 3D U-Net, 150 epochs: about 1.5 hours
- SegResNet, 150 epochs: about 7–8 hours

On a shared cluster with a wall-time limit, a run may span several jobs. The resume feature handles this.

**Running out of GPU memory:** shrink the patch, for example `--roi-size 144 144 48`.

**Running out of system RAM:** cache less of each split in memory, for example `--cache-rate 0.3`. You can also lower `--cache-workers`.

**Unstable data loading on a cluster:** set `--loader-workers 0` (the default) or `1`.

**Slow startup:** expected. Each volume is preprocessed once and cached before the first epoch.

**AMP problems on older GPUs:** use `--no-amp`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError: Cannot find dataset directory` | Add `--download`, or point `--data-dir` at the folder that contains `Task03_Liver/` |
| CUDA out of memory | Use a smaller `--roi-size` |
| Process killed while caching | Use a smaller `--cache-rate` |
| `evaluate` cannot find weights | Train first, or pass `--weights` |

---

## Acknowledgements

- [MONAI](https://monai.io/) and [PyTorch](https://pytorch.org/)
- Medical Segmentation Decathlon: Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 13, 4128 (2022). The liver data comes from the LiTS challenge.
- This project started as a group course project for ENSF 617. The original report is in [`docs/original_group_report.pdf`](docs/original_group_report.pdf). This version reorganizes the code into a configurable package with a command-line interface. It also adds full-state resuming and test-set reporting.
