from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import LambdaLR,CosineAnnealingWarmRestarts,StepLR

from dataset_miniscapes import DatasetMiniscapes
from model_deeplab_v3_plus import ModelDeepLabV3Plus
from branched_model import BranchedDeepLabV3Plus
from distillated import DistDeepLabV3Plus


def resolve_dataset_class(name):
    return {
        'miniscapes': DatasetMiniscapes,
    }[name]


def resolve_model_class(name):
    return {
        'deeplabv3p': ModelDeepLabV3Plus,
        "branchedmodel": BranchedDeepLabV3Plus,
        "distilatedmodel": DistDeepLabV3Plus,

    }[name]


def resolve_optimizer(cfg, params):
    if cfg.optimizer == 'sgd':
        return SGD(
            params,
            lr=cfg.optimizer_lr,
            momentum=cfg.optimizer_momentum,
            weight_decay=cfg.optimizer_weight_decay,
        )
    elif cfg.optimizer == 'adam':
        return Adam(
            params,
            lr=cfg.optimizer_lr,
            weight_decay=cfg.optimizer_weight_decay,
        )
    else:
        raise NotImplementedError


def resolve_lr_scheduler(cfg, optimizer):
    if cfg.lr_scheduler == 'poly':
        return LambdaLR(
            optimizer,
            lambda ep: max(1e-6, (1 - ep / cfg.num_epochs) ** cfg.lr_scheduler_power)
        )
    elif cfg.lr_scheduler == 'CosAnnWarmup':
        print('using CosineWarmpup Scheduler')
        return CosineAnnealingWarmRestarts(
            optimizer,T_0 =cfg.lr_scheduler_CosAnnWarmpup_T0, T_mult=1, eta_min=cfg.optimizer_lr*1e-2, last_epoch=-1, verbose=False
           
        )
    elif cfg.lr_scheduler == 'StepLR':
        return StepLR(
            optimizer,step_size=40,gamma=0.1, last_epoch=-1, verbose=False
           
        )
    else:
        raise NotImplementedError
