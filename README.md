# 3D CT Scan Liver Segmentation Utilizing Deep Learning Methods and Libraries (MONAI + PyTorch)

This project implements **3D liver segmentation** from CT volumes using a deep learning pipeline built with **MONAI** and **PyTorch**. The model is trained on the **Medical Segmentation Decathlon (Task03_Liver)** dataset and includes a full workflow from preprocessing to inference.

---

## Features

- 3D U-Net for volumetric segmentation
- MONAI-based data pipeline and transforms
- Dice + Cross Entropy loss (DiceCELoss)
- AdamW optimizer with learning rate scheduling
- Automatic Mixed Precision (AMP) for faster training
- Validation-based checkpointing (Dice score)
- Sliding-window inference
- Saved training metrics and qualitative predictions

---

## Project Structure

```
train_model.py     # Main script (training + inference)
model.py           # Model, loss, optimizer, scheduler
training.py        # Training loop, validation, checkpointing
inference.py       # Inference and output visualization
dataloaders.py     # Dataset loading and splitting
transforms.py      # Preprocessing and augmentations
```

---

## Installation

### Requirements
- Python 3.10+
- PyTorch and all related dependencies
- MONAI and all related dependencies

### Install Required Libraries

```
pip install torch torchvision torchaudio -> install relevant PyTorch libraries (for NVIDIA GPUs, may need to manually install the appropriate PyTorch library relevant to the latest Drivers)
pip install matplotlib
pip install tqdm
pip install "monai[all]" -> to install MONAI and all related dependencies
```

---

### Dataset Download and Program Execution Steps

- First, make sure to download all relevant libraries (see the above sections)

- Set download=True in dataloaders.py for the first run of the whole program. This enables downloading of the dataset

- In train_model.py, update BASE_DIR to the root directory of the repo (where train_model.py exists)

- Run python train_model.py in the root directory

- (Optional) To execute the SegResNet version of the code, copy and paste all files from the SegResNet Code/ directory into the root directory

- Following the first execution, expect to see the dataset downloading and a progress bar in the terminal, followed by dataset loading and text describing the dataset size and splits, and finally the execution of each epoch

- NOTE: The dataset will download to the main directory, it will be VERY large (anticipate 50GB total required space, half for the zipped folder and another for the unzipped variant)

- Following the first execution of the code and downloading of the dataset, set download=False in dataloaders.py for subsequent executions

---

## Training/Model Details

- Model: 3D U-Net and SegResNet (Alternative Code) 
- Patch size: (192, 192, 64)  
- Epochs: 150 (100 for SegResNet version)
- Batch size: 1  
- Performance Metrics: Dice + Cross Entropy Loss and Dice Score
- Optimizer: AdamW (lr=1e-4)
- Scheduler: ReduceLROnPlateau   
- AMP + GradScaler + autocast: Enabled

---

## Expected Outputs

- best_model.pth  
- checkpoint.pth  
- training_metrics.png: This contains graphs of total loss (Combined Dice and Cross Entropy Loss for Training and Validation), Validation Dice Loss, and Final Test Dice Score
- inference_outputs/: This contains an example of a CT scan's 2D slices showing the original slice, ground truth for liver segmentation, and the model inference

---

## Examples of Expected Outputs for Metrics and Inference outputs
![Training Metrics](Example%20Output%20Images/Final_Metrics_Graphs.png)

![Inference Output](Example%20Output%20Images/2D_Slice_Inference_Output.png)

## Expected Run Time

- NVIDIA RTX 3080 16GB VRAM: ~1.5 hours for 150 epochs on U-Net architecture and ~7-8 hours for 150 epochs on SegResNet
- CPU: Unknown, but should be many orders of magnitude slower
- TALC Cluster: Potentially greater than 24 hours (this is okay, as our code does checkpointing in the case of timeouts. See section below for more details)

---

## Performance Tuning

- Reduce num_workers in dataloaders.py if needed (1 is a stable number for TALC, typically)
- Adjust patch size throughout code (reduce from the current (192, 192, 64) in all python files in the repo)
- Reduce number of epochs (as little as 60 epochs can be sufficient with the standard patch size)
- Disable AMP if needed (but typically, AMP should improve run time/efficiency significantly. Especially for modern NVIDIA GPUs) 

---

## Handling Cluster Timeouts And/Or Unexpected Machine Interrupts

- Our program supports checkpointing and resuming, which is saved via `checkpoint.pth`
- In the case that a timeout does occur, simply run the program again and it will pick up from the last checkpoint

---

## Troubleshooting

- Dataset issues → check BASE_DIR  
- If out of memory is experienced during a run, reduce patch size throughout code (from (192, 192, 64) to something smaller by a factor of 3/4 for all dimensions or more)
- Slow startup is to be expected, especially if the code is executed for the first time. The order of execution is: download full dataset (~26GB), load data with dataloaders, then run training and inference

---

## Acknowledgements for Libaries and Dataset Utilized

- MONAI  
- PyTorch
- Medical Segmentation Decathlon Liver Dataset
