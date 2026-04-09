import torch
from monai.networks.nets import SegResNet
from monai.networks.layers import Norm
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric


class LiverModel():
    def __init__(self,device):
        self.model = SegResNet(
            spatial_dims=3,
            init_filters=16,
            in_channels=1,
            out_channels=1,
            dropout_prob=0.0,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        ).to(device)

        self.loss_fn = DiceCELoss(
            sigmoid=True, 
            squared_pred=True, 
            lambda_dice=1.0, 
            lambda_ce=1.0
        )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )

        self.dice_metric = DiceMetric(include_background=False, reduction="mean")
        self.post_pred  = lambda x: (torch.sigmoid(x) > 0.5).float()
