import os
import random
from typing import Literal, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from monai.utils import set_determinism

from cfg import *


def checkpoint_training(cfg, model, optimizer, epoch, seed):
    ckp = {}
    ckp["model"] = model.state_dict()
    ckp["optimizer"] = optimizer.state_dict()
    ckp["seed"] = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )
    ckp["cfg"] = cfg
    ckp["epoch"] = epoch
    save_folder = os.path.join(root_dir, "models")
    if not os.path.isdir(save_folder):
        os.makedirs(save_folder)
    save_name = f"{cfg.dataset}_{seed}_last_{model.res_dropout_prob}_{model.recon}_{cfg.fold}.pth"
    torch.save(ckp, os.path.join(save_folder, save_name))


def load_pretrained_weights(network, pretrained_dict, verbose=False):
    model_dict = network.state_dict()
    # verify that all but the segmentation layers have the same shape
    skip = []
    for key, _ in pretrained_dict.items():
        if not (key in model_dict):
            print(f"Key {key} is missing in the model weights.")
            # assert False, ""
            skip.append(key)
        else:
            if not model_dict[key].shape == pretrained_dict[key].shape:
                print(
                    f"The shape of the parameters of key {key} is not the same. Pretrained model: "
                    f"{pretrained_dict[key].shape}; your network: {model_dict[key].shape}. The pretrained model "
                    f"does not seem to be compatible with your network."
                )
                skip.append(key)
                # assert False, ""

    print("Skipping ", skip)
    pretrained_dict = {
        k: v
        for k, v in pretrained_dict.items()
        if (k in model_dict.keys()) and not (k in skip)
    }
    model_dict.update(pretrained_dict)

    print("################### Loading pretrained weights ####################")
    if verbose:
        print(
            "Below is the list of overlapping blocks in pretrained model and nnUNet architecture:"
        )
        for key, value in pretrained_dict.items():
            print(key, "shape", value.shape)
        print("################### Done ###################")
    network.load_state_dict(model_dict)
    return network


def try_load_checkpoint(
    cfg, model, optimizer, seed, epoch: int = 0, model_orig: Optional[str] = None
):
    if not cfg.recon_only:
        set_determinism(seed=seed)
        return model.to(device), optimizer, 0

    model_dir = root_dir
    if (not cfg.model_eval == "None") and (not cfg.model_eval == cfg.dataset):
        model_orig = cfg.model_eval
        print("model_orig", model_orig)
        model_dir = (
            "/globalscratch/ucl/irec/darimez/abdo1k"
            if model_orig == "ABDO1k"
            else "/globalscratch/ucl/irec/darimez/monai"
        )
        model_dir = (
            "/globalscratch/ucl/irec/darimez/lung"
            if model_orig == "LUNG"
            else model_dir
        )
        model_dir = (
            "/globalscratch/ucl/irec/darimez/pancreas"
            if model_orig == "pancreas"
            else model_dir
        )

    try:
        print("Loading checkpoint")
        ckp_path = os.path.join(
            root_dir,
            f"models/model_{cfg.dataset}_{cfg.random_seed}_{epoch}_{cfg.model.res_dropout_prob}_{cfg.model.res_dropout_prob_recon}_{cfg.model.dropout_prob}_{cfg.model.recon}_{cfg.recon_only}.pth",
        )
        ckp = torch.load(ckp_path, weights_only=False)
        model = load_pretrained_weights(model, ckp["model"])

        print(f"Starting from epoch {ckp['epoch']}, {cfg.recon_only}")
        return (
            model.to(device),
            optimizer,
            ckp["epoch"] if not cfg.recon_only else 0,
        )  #
    except Exception as err:  # no checkpoints
        raise
        print(err)
        print("Failed loading, starting from scratch")
        set_determinism(seed=seed)
        return model.to(device), optimizer, 0


def linear_schedule(bias, length, base_lr):
    if DATASET == "ABDO1k":
        nb_per_ep = (600) // nbs
    elif DATASET == "pancreas":
        nb_per_ep = (200 * 3) // nbs
    elif DATASET == "LUNG":
        nb_per_ep = (320 * 2) // nbs
    else:
        nb_per_ep = 388 // nbs  # *16

    def lr_fn(step):
        # step = step + 30 * nb_per_ep
        lr = 1
        if step < length:  # and False:
            if bias:
                lr = 1 + (10 - 1) * (length - step) / length
            else:
                lr = 1 + (1e-3 - 1) * (length - step) / length
        else:
            decay = 1 + np.cos(
                np.pi * (step - length) / (nb_per_ep * 50 - length)
            )  # 40
            min_ = base_lr * 0.01
            lr = min_ + 0.5 * (base_lr - min_) * decay
            lr = lr / base_lr
        """
        elif step>=nb_per_ep*80: # around 60 epochs
            lr = 0.01
        elif step>=nb_per_ep*40: # around 30 epochs
            lr = 0.1
        """
        return lr

    return lr_fn


def parallel_same_direction(v: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """
    Get the component of v parallel to d, but only if it points in the same direction.
    Otherwise returns zero.
    """
    d_norm_sq = (d * d).sum(dim=-1, keepdim=True)  # ||d||^2
    dot = (v * d).sum(dim=-1, keepdim=True)  # v · d
    # coeff = torch.clamp(dot, min=0) / d_norm_sq    # only keep same-direction part
    return v - dot / d_norm_sq
    # coeff * d


class Mixed_AdamLR:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Union[
            torch.optim.lr_scheduler._LRScheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        ],
        clipping: Optional[Literal["norm", "value"]] = None,
    ):
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.scaler = torch.GradScaler(
            "cuda", init_scale=2**12, growth_interval=10000000000000, enabled=AMP
        )
        self.clipping = clipping

    def get_params(self):
        params = []
        params.extend(p["params"] for p in self.optimizer.param_groups)
        return params

    def scan_params(self, model=None):
        if model is None:
            params = []
            for ip, p in enumerate(self.optimizer.param_groups):
                params.append(p)
            return params
        else:
            for name, param in model.named_parameters():
                print(name, 0 if param.grad is None else param.grad.mean())
        # pppp
        return None

    def state_dict(self):
        state = {}
        state["optimizer"] = self.optimizer.state_dict()
        state["lr_scheduler"] = self.lr_scheduler.state_dict()
        state["lr_scheduler_step"] = self.lr_scheduler._step_count
        state["scaler"] = self.scaler.state_dict()
        state["clipping"] = self.clipping
        return state

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.lr_scheduler._step_count = state["lr_scheduler_step"]
        self.scaler.load_state_dict(state["scaler"])
        self.clipping = state["clipping"]

    def step(self, loss, model, regularisation=None):
        scale = self.scaler.get_scale()

        self.scaler.scale(loss).backward(retain_graph=regularisation is not None)
        if self.clipping is not None:
            self.scaler.unscale_(self.optimizer)
            # params = self.get_params() # scan_params() # model)
            clip = (
                nn.utils.clip_grad_norm_
                if self.clipping == "norm"
                else nn.utils.clip_grad_value_
            )
            clip(model.parameters(), 1)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        stepped = True
        if not (scale > self.scaler.get_scale()):
            if scale < self.scaler.get_scale():
                print("increased scale")

            self.lr_scheduler.step()
        else:
            print("skipping step, reducing scale")
            stepped = False
        self.optimizer.zero_grad()
        return stepped


def get_optimizer(cfg, model, LR=None, WD=None, betas=(0.99, 0.999), optim="adam"):
    recon_only, recon = cfg.recon_only, cfg.model.recon
    params = {
        "seg": {"bias": [], "bn": [], "weight": []},
        "recon": {"bias": [], "bn": [], "weight": []},
    }
    for name, param in model.named_parameters():
        name = name.lower()
        branch = params[
            "recon"
            if ("_bis" in name or "vq" in name) or ("reconstruction_branch" in name)
            else "seg"
        ]
        if NNUNET and not (
            ("reconstruction_branch" in name) or ("conv_blocks_context.0" in name)
        ):
            pass  # param.require_grad = False
        if "bias" in name:
            branch["bias"].append(param)
        elif "bn" in name:
            branch["bn"].append(param)
        else:
            branch["weight"].append(param)

    optim = "SGD"
    if optim == "SGD":
        LR = 1e-2  # if cfg.dataset=="ABDO1k" else 1e-2
        LR2 = 1e-2  #  if cfg.dataset=="ABDO1k" else 1e-2
        optim = torch.optim.SGD
        kwargs = {"momentum": 0.99, "nesterov": True}
    else:
        LR = 1e-3  # if cfg.dataset=="ABDO1k" else 1e-2
        LR2 = 1e-3  #  if cfg.dataset=="ABDO1k" else 1e-2
        optim = torch.optim.AdamW
        kwargs = {"betas": (0.9, 0.99)}

    if cfg.dataset == "ABDO1k":
        nb_per_ep = (600) // nbs
        # LR = 1e-3
        # length = 10 * nb_per_ep
    elif cfg.dataset == "pancreas":
        nb_per_ep = (200 * 3) // nbs
        # LR = 1e-3
        # length = 10 * nb_per_ep
    elif cfg.dataset == "LUNG":
        nb_per_ep = (320 * 2) // nbs
    else:
        nb_per_ep = 388 // nbs  # *16
    length = 2 * nb_per_ep
    length2 = nb_per_ep

    if recon_only:
        print("recon only")
        optimizer = optim(params["recon"]["bias"], lr=LR2, weight_decay=0, **kwargs)
        optimizer.add_param_group(
            {
                "params": params["recon"]["weight"],
                "lr": LR2,
                "weight_decay": 0 if WD is None else WD,
            }
        )
        optimizer.add_param_group(
            {"params": params["recon"]["bn"], "lr": LR2, "weight_decay": 0}
        )
        lr_lambda = [
            linear_schedule(True, length2, LR2),
            linear_schedule(False, length2, LR2),
            linear_schedule(False, length2, LR2),
        ]
    elif not recon:
        print("seg only")
        optimizer = optim(params["seg"]["bias"], lr=LR, weight_decay=0, **kwargs)
        optimizer.add_param_group(
            {
                "params": params["seg"]["weight"],
                "lr": LR,
                "weight_decay": 0 if WD is None else WD,
            }
        )
        optimizer.add_param_group(
            {"params": params["seg"]["bn"], "lr": LR, "weight_decay": 0}
        )
        lr_lambda = [
            linear_schedule(True, length, LR),
            linear_schedule(False, length, LR),
            linear_schedule(False, length, LR),
        ]
    else:
        print("Joint learning")
        optimizer = optim(params["seg"]["bias"], lr=LR, weight_decay=0, **kwargs)
        optimizer.add_param_group(
            {"params": params["seg"]["weight"], "weight_decay": 0 if WD is None else WD}
        )
        optimizer.add_param_group({"params": params["seg"]["bn"], "weight_decay": 0})
        optimizer.add_param_group(
            {"params": params["recon"]["bias"], "lr": LR2, "weight_decay": 0}
        )
        optimizer.add_param_group(
            {
                "params": params["recon"]["weight"],
                "lr": LR2,
                "weight_decay": 0 if WD is None else WD,
            }
        )
        optimizer.add_param_group(
            {"params": params["recon"]["bn"], "lr": LR2, "weight_decay": 0}
        )

        lr_lambda = [
            linear_schedule(True, length, LR),
            linear_schedule(False, length, LR),
            linear_schedule(False, length, LR),
            linear_schedule(True, length2, LR2),
            linear_schedule(False, length2, LR2),
            linear_schedule(False, length2, LR2),
        ]

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    optim = Mixed_AdamLR(optimizer, lr_scheduler)  # , clipping='value')
    return optim
