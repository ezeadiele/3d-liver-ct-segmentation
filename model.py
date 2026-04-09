import torch
from monai.networks.nets import UNet
from monai.networks.layers import Norm
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric


class LiverModel():
    def __init__(self,device):
        self.model = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,         
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm=Norm.BATCH,
        ).to(device)

        self.loss_fn = DiceCELoss(
            sigmoid=True, 
            squared_pred=True, 
            lambda_dice=1.0, 
            lambda_ce=1.0
        )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4) 
        #self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100, eta_min=1e-6)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )

        self.dice_metric = DiceMetric(include_background=False, reduction="mean")
        self.post_pred  = lambda x: (torch.sigmoid(x) > 0.5).float()
