import torch

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    MapLabelValued,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
    EnsureTyped,
    SpatialPadd
)
class LiverTransforms():

    def __init__(self):
        # --- Training transforms ---
        self.train_transforms = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),

            # Merge tumor label (2) into liver label (1) → binary segmentation
            MapLabelValued(
                keys=["label"],
                orig_labels=[0, 1, 2],
                target_labels=[0, 1, 1]
            ),

            # Resample to consistent voxel spacing (anistropic)
            Spacingd(
                keys=["image", "label"],
                pixdim=(1.5, 1.5, 2.0),
                mode=("bilinear", "nearest")
            ),

            # Standardize orientation
            Orientationd(keys=["image", "label"], axcodes="RAS"),

            # Normalize to [0, 1]
            ScaleIntensityRanged(
                keys=["image"],
                a_min=-100, a_max=400,   # liver HU window
                b_min=0.0, b_max=1.0,
                clip=True,
            ),
            # Remove background to reduce memory usage
            CropForegroundd(keys=["image", "label"], source_key="image"),
            
            SpatialPadd(keys=["image", "label"], spatial_size=(192, 192, 64)),
            # Random crops centered on foreground (label) voxels, to balance ratio of positive to negative samples for the batch
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=(192, 192, 64),
                pos=1, neg=1,
                num_samples=4,
                image_key="image",
                image_threshold=0,
            ),

            # Augmentations
            RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
            RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
            RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.5),
            RandRotate90d(keys=["image", "label"], prob=0.1, max_k=3),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),

            EnsureTyped(keys=["image", "label"],  dtype=torch.float32)
        ])

        # --- Validation/Test transforms (no augmentation, no random crops) ---
        self.val_transforms = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            MapLabelValued(
                keys=["label"],
                orig_labels=[0, 1, 2],
                target_labels=[0, 1, 1]
            ),
            Spacingd(
                keys=["image", "label"],
                pixdim=(1.5, 1.5, 2.0),
                mode=("bilinear", "nearest")
            ),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=-100, a_max=400,   # liver HU window
                b_min=0.0, b_max=1.0,
                clip=True,
            ),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            SpatialPadd(keys=["image", "label"], spatial_size=(192, 192, 64)),
            EnsureTyped(keys=["image", "label"],  dtype=torch.float32),
        ])
