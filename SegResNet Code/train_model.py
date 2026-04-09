import torch
import os

from training import LiverTraining
from model import LiverModel
from inference import LiverInference
from dataloaders import LiverDataLoader
from transforms import LiverTransforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = r"C:\Users\jngdj\OneDrive\Desktop\Masters\ENSF 617\Final_Project\Sop_Branch"
SAVE_PATH = "best_model.pth"
USE_AMP = True

def main():
    transforms = LiverTransforms()
    val_transforms = transforms.val_transforms
    train_transforms = transforms.train_transforms

    dataloaders = LiverDataLoader(train_transforms, val_transforms, BASE_DIR)
    train_loader = dataloaders.train_loader
    val_loader = dataloaders.val_loader
    test_loader = dataloaders.test_loader

    #Need to change name of LiverModel class because its confusing, the class contains for than just the model
    model = LiverModel(device)
    unet = model.model
    optimizer = model.optimizer
    loss_fn = model.loss_fn
    scheduler = model.scheduler
    dice_metric = model.dice_metric
    post_pred = model.post_pred
    #post_label = model.post_label

    MODEL_PATH = os.path.join(BASE_DIR, SAVE_PATH)
    # Resume if checkpoint exists
    """if os.path.exists(MODEL_PATH):
        print(" Resuming from:", MODEL_PATH)
        unet.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    """
    training_loop = LiverTraining(unet, device, train_loader, val_loader, optimizer, loss_fn, dice_metric, post_pred, scheduler, BASE_DIR, SAVE_PATH, use_amp=USE_AMP)
    training_loop()

    inference = LiverInference(unet, test_loader, post_pred, dice_metric, device, BASE_DIR, SAVE_PATH, use_amp=USE_AMP)
    inference()

if __name__ == "__main__":
    main()
