import torch
import matplotlib.pyplot as plt
from torch.amp import autocast
import os
 
from tqdm import tqdm
 
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch
 
 
class LiverInference():
    def __init__(self, model, test_loader, post_pred, dice_metric, device, base_dir, save_path, save_dir="inference_outputs", use_amp=True):
        self.model = model
        self.test_loader = test_loader
        self.post_pred = post_pred
        self.dice_metric = dice_metric
        self.device = device
        self.base_dir = base_dir
        self.save_path = save_path
        self.save_dir = os.path.join(self.base_dir, save_dir)
        self.use_amp = use_amp and device.type == "cuda"
        os.makedirs(self.save_dir, exist_ok=True)
 
 
    def _save_slice(self, image, label, pred, case_idx):
        """Save a mid-axial slice showing image, ground truth, and prediction side by side."""
 
        # Take middle slice along z axis
        z_mid = image.shape[-1] // 2
 
        img_slice  = image[0, :, :, z_mid].cpu().numpy()
        lbl_slice  = label[0, :, :, z_mid].cpu().numpy()
        pred_slice = pred[0, :, :, z_mid].cpu().numpy()
 
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
 
        axes[0].imshow(img_slice, cmap="gray")
        axes[0].set_title("Image")
        axes[0].axis("off")
 
        axes[1].imshow(img_slice, cmap="gray")
        axes[1].imshow(lbl_slice, cmap="Reds", alpha=0.4)
        axes[1].set_title("Ground truth")
        axes[1].axis("off")
 
        axes[2].imshow(img_slice, cmap="gray")
        axes[2].imshow(pred_slice, cmap="Blues", alpha=0.4)
        axes[2].set_title("Prediction")
        axes[2].axis("off")
 
        plt.suptitle(f"Case {case_idx} — mid axial slice (z={z_mid})", fontsize=12)
        plt.tight_layout()
 
        save_path = os.path.join(self.save_dir, f"case_{case_idx:03d}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved: {save_path}")
 
 
    def __call__(self):
        self.model.load_state_dict(torch.load(os.path.join(self.base_dir, self.save_path), map_location=self.device))
        self.model.eval()
 
        with torch.no_grad():
            for case_idx, batch in enumerate(tqdm(self.test_loader)):
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                with autocast("cuda", enabled=self.use_amp):
                    outputs = sliding_window_inference(images, roi_size=(192, 192, 64), sw_batch_size=2, predictor=self.model)

                outputs_pred = [self.post_pred(i) for i in decollate_batch(outputs)]
                self.dice_metric(y_pred=outputs_pred, y=decollate_batch(labels))
 
                # Save image for each case in test set
                self._save_slice(
                    image=images[0],
                    label=labels[0],
                    pred=outputs_pred[0],
                    case_idx=case_idx
                )
 
            test_dice = self.dice_metric.aggregate().item()
            self.dice_metric.reset()
            print(f"Test Dice: {test_dice:.4f}")
