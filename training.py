import torch
from torch.amp import autocast, GradScaler
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch

class LiverTraining():
    def __init__(self, model, device, train_loader, val_loader, optimizer, loss_fn, dice_metric, post_pred, scheduler, base_dir, save_path, use_amp=True):
        self.max_epochs = 150
        #self.best_dice = 0.0
        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn 
        self.scheduler = scheduler
        self.dice_metric = dice_metric
        self.post_pred = post_pred
        self.base_dir = base_dir
        self.save_path = save_path
        
        self.use_amp = use_amp and device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        # Tracking metrics
        self.train_losses = []
        self.train_dice_subloss = []
        #self.train_ce_subloss = []
        
        self.val_losses = []
        self.val_dice_subloss = [] # Added
        #self.val_ce_subloss = []   # Added
        self.val_dices = [] 


    def _save_checkpoint(self, epoch, best_dice):
        checkpoint = {
            "epoch":           epoch,
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_dice":       best_dice,
            "train_losses":    self.train_losses,
            "val_losses":      self.val_losses,
            "val_dices":       self.val_dices,
            "val_dice_subloss":self.val_dice_subloss
        }
        torch.save(checkpoint, os.path.join(self.base_dir, "checkpoint.pth"))

    def _load_checkpoint(self):
        checkpoint_path = os.path.join(self.base_dir, "checkpoint.pth")
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])
            self.train_losses = checkpoint["train_losses"]
            self.val_losses   = checkpoint["val_losses"]
            self.val_dices    = checkpoint["val_dices"]
            self.val_dice_subloss = checkpoint["val_dice_subloss"]
            print(f"Resumed from epoch {checkpoint['epoch'] + 1}")
            return checkpoint["epoch"] + 1, checkpoint["best_dice"]
        return 0, 0

    def plot_metrics(self):
        epochs = range(1, len(self.train_losses) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 1. Total Loss (Comparison)
        axes[0].plot(epochs, self.train_losses, label="Train Total", color="blue")
        axes[0].plot(epochs, self.val_losses, label="Val Total", color="orange", linestyle="--")
        axes[0].set_title("Total Loss (Dice + CE)")
        axes[0].legend()

        # 2. Sub-Loss Breakdown (Validation focus)
        axes[1].plot(epochs, self.val_dice_subloss, label="Val Dice Loss", color="green")
        #axes[1].plot(epochs, self.val_ce_subloss, label="Val CE Loss", color="red")
        axes[1].set_title("Validation Loss Components")
        axes[1].legend()

        # 3. Final Performance Metric
        axes[2].plot(epochs, self.val_dices, label="Val Dice Score", color="purple")
        axes[2].set_title("Final Dice Metric (Post-Processed)")
        axes[2].legend()

        for ax in axes: ax.grid(True); ax.set_xlabel("Epoch")
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, "training_metrics.png"))
        plt.close()

    def __call__(self):
        # ... (checkpoint loading logic same as before)
        start_epoch, best_dice = self._load_checkpoint() 
        for epoch in tqdm(range(start_epoch, self.max_epochs)):
            # --- TRAINING PHASE ---
            self.model.train()
            t_total, t_dice = 0, 0
            for batch in tqdm(self.train_loader, desc=f"Epoch {epoch+1} Train"):
                images, labels = batch["image"].to(self.device), batch["label"].to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                
                # Switch to autocast to do output and loss calculations (FP16 is much faster with CUDA GPUs)
                with autocast("cuda", enabled=self.use_amp):
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)
                
                # Upscale the loss prior to backprop calculations, so as to not lose too much precision and reduce the risk of underflow
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                with torch.no_grad():
                    t_total += loss.item()
                    t_dice += self.loss_fn.dice(outputs.float(), labels).item()
        
            self.train_losses.append(t_total / len(self.train_loader))
            self.train_dice_subloss.append(t_dice / len(self.train_loader))
            #self.train_ce_subloss.append(t_ce / len(self.train_loader))
            print(f"Epoch {epoch+1}/{self.max_epochs} — Train DiceCELoss: {t_total/len(self.train_loader):.4f}\n")
            print(f"Epoch {epoch+1}/{self.max_epochs} — Train DiceLoss: {t_dice/len(self.train_loader):.4f}\n")
            #print(f"Epoch {epoch+1}/{self.max_epochs} — Train CELoss: {t_ce/len(self.train_loader):.4f}\n")
            # --- VALIDATION PHASE ---
            self.model.eval()
            v_total, v_dice = 0, 0
            with torch.no_grad():
                for batch in tqdm(self.val_loader, desc="Validating"):
                    images, labels = batch["image"].to(self.device), batch["label"].to(self.device)
                    
                    with autocast("cuda", enabled=self.use_amp):
                        outputs = sliding_window_inference(images, (192, 192, 64), 2, self.model)
                    
                    # Capture all components for val
                    v_total += self.loss_fn(outputs.float(), labels).item()
                    v_dice += self.loss_fn.dice(outputs.float(), labels).item()

                    # Dice Metric (The 0.0-1.0 score)
                    outputs_post = [self.post_pred(i) for i in decollate_batch(outputs)]
                    self.dice_metric(y_pred=outputs_post, y=decollate_batch(labels))

            self.val_losses.append(v_total / len(self.val_loader))
            self.val_dice_subloss.append(v_dice / len(self.val_loader))
            #self.val_ce_subloss.append(v_ce / len(self.val_loader))
            
            # Aggregate Dice Metric
            current_dice = self.dice_metric.aggregate().item()
            self.val_dices.append(current_dice)
            print(f"Epoch {epoch+1}/{self.max_epochs} — Val DiceScore: {(current_dice):.4f}\n")
            self.dice_metric.reset()
            
            if current_dice > best_dice:
                best_dice = current_dice
                torch.save(self.model.state_dict(), os.path.join(self.base_dir, self.save_path))
                print(f"Saved new best model (Dice: {best_dice:.4f})")

            # Step scheduler and save logic
            self.scheduler.step(self.val_losses[-1])
            self.plot_metrics()
            # ... (checkpoint saving)
            self._save_checkpoint(epoch, best_dice)
