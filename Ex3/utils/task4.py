import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.autograd import Variable
import numpy as np
class RegressionLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.loss = nn.SmoothL1Loss()

    def forward(self, pred, target, iou):
        '''
        Task 4.a
        We do not want to define the regression loss over the entire input space.
        While negative samples are necessary for the classification network, we
        only want to train our regression head using positive samples. Use 3D
        IoU ≥ 0.55 to determine positive samples and alter the RegressionLoss
        module such that only positive samples contribute to the loss.
        input
            pred (N,7) predicted bounding boxes
            target (N,7) target bounding boxes
            iou (N,) initial IoU of all paired proposal-targets
        useful config hyperparameters
            self.config['positive_reg_lb'] lower bound for positive samples
        '''
        loss_location = []
        loss_size = []
        loss_rotation = []
        for i in range(iou.shape[0]):
            if iou[i] >= self.config["positive_reg_lb"]:
                loss_location.append(
                    self.loss(
                        torch.as_tensor(pred[i, :3]), torch.as_tensor(target[i, :3])
                    )
                )
                loss_size.append(
                    self.loss(
                        torch.as_tensor(pred[i, 3:6]), torch.as_tensor(target[i, 3:6])
                    )
                )
                loss_rotation.append(
                    self.loss(
                        torch.as_tensor(pred[i, -1]), torch.as_tensor(target[i, -1])
                    )
                )

        if len(loss_location) > 0:
            loss_location = torch.stack(loss_location)
            loss_size = torch.stack(loss_size)
            loss_rotation = torch.stack(loss_rotation)
            return (torch.mean(loss_location) + 3* torch.mean(loss_size) + torch.mean(loss_rotation)).to("cuda:0" if torch.cuda.is_available() else "cpu")

        else:
            return torch.tensor(0).to("cuda:0" if torch.cuda.is_available() else "cpu")



class ClassificationLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.loss = nn.BCELoss()

    def forward(self, pred, iou):
        '''
        Task 4.b
        Extract the target scores depending on the IoU. For the training
        of the classification head we want to be more strict as we want to
        avoid incorrect training signals to supervise our network.  A proposal
        is considered as positive (class 1) if its maximum IoU with ground
        truth boxes is ≥ 0.6, and negative (class 0) if its maximum IoU ≤ 0.45.
            pred (N,7) predicted bounding boxes
            iou (N,) initial IoU of all paired proposal-targets
        useful config hyperparameters
            self.config['positive_cls_lb'] lower bound for positive samples
            self.config['negative_cls_ub'] upper bound for negative samples
        '''
        target_list = []
        pred_list = []

        for i in range(iou.shape[0]):
            if(iou[i] >= self.config['positive_cls_lb']):
               target_list.append(1)
               pred_list.append(pred[i])
            elif(iou[i] <= self.config['negative_cls_ub']):
               target_list.append(0)
               pred_list.append(pred[i])
        pred = torch.stack(pred_list).squeeze()
        target = torch.as_tensor(target_list).float().to("cuda:0" if torch.cuda.is_available() else "cpu")

        return self.loss(pred,target).to("cuda:0" if torch.cuda.is_available() else "cpu")
