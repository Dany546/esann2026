import gc
import json
import os
import random
from typing import List

import hydra
import numpy as np
import psutil
import torch
import torch.nn.functional as F
import wandb
from monai.data import (
    DataLoader,
)
from omegaconf import DictConfig
from tqdm import tqdm

from cfg import *
from data import get_loader
from metrics import added_path_length, surface_dice
from torch_utils import get_optimizer, try_load_checkpoint
from Unet_model import LiteSegResNet3D
from utils import (
    MetricStore,
    compute_local_stats,
    gaussian_kernel,
    get_dice,
    get_seeds,
    set_seeds,
)
from validation import batch_stats, validate, validate_inf


def non_zero_map(x, norm=False):
    out = (x > -1).any(1).unsqueeze(1).type(x.type())
    reduce_axes = tuple(range(1, out.dim()))
    if norm:
        out /= out.mean() if self.training else out.mean(dim=reduce_axes, keepdim=True)
    return out


class TTAWrapper(torch.nn.Module):
    def __init__(self, model, blur_only=False, flip_only=False, small=False):
        """
        model: your trained PyTorch model
        augmentations: list of (forward_fn, backward_fn) tuples
                       forward_fn  = augmentation applied before inference
                       backward_fn = inverse transform to map back predictions
        """
        super().__init__()
        self.model = model
        augmentations = [
            (lambda x: x, lambda x: x),
            (lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
            (lambda x: torch.flip(x, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
            (lambda x: torch.flip(x, dims=[-3]), lambda x: torch.flip(x, dims=[-3])),
            (
                lambda x: torch.flip(x, dims=[-2, -1]),
                lambda x: torch.flip(x, dims=[-2, -1]),
            ),
            (
                lambda x: torch.flip(x, dims=[-3, -1]),
                lambda x: torch.flip(x, dims=[-3, -1]),
            ),
            (
                lambda x: torch.flip(x, dims=[-3, -2]),
                lambda x: torch.flip(x, dims=[-3, -2]),
            ),
            (
                lambda x: torch.flip(x, dims=[-3, -2, -1]),
                lambda x: torch.flip(x, dims=[-3, -2, -1]),
            ),
        ]
        if small:
            augmentations = [
                (lambda x: x, lambda x: x),
                (
                    lambda x: torch.flip(x, dims=[-1]),
                    lambda x: torch.flip(x, dims=[-1]),
                ),
                (
                    lambda x: torch.flip(x, dims=[-2]),
                    lambda x: torch.flip(x, dims=[-2]),
                ),
                (
                    lambda x: torch.flip(x, dims=[-3]),
                    lambda x: torch.flip(x, dims=[-3]),
                ),
            ]
        self.augmentations = augmentations if not blur_only else []
        self.kernel = gaussian_kernel(11, 1.0, 4 if DATASET == "Brats" else 1).to(
            device
        )
        self.flip_only = flip_only
        self.blur_only = blur_only

    def forward_(self, x, mask, fwd, bwd, blur=False):
        # Apply augmentation
        aug_x = fwd(x)
        if blur:
            aug_x = F.conv3d(aug_x, self.kernel, padding=5, groups=x.size(1))
            aug_x = aug_x * mask + mask - 1
        # Forward pass
        """
        self.model.recon_only = True ; self.model.seg_only = False ; self.model.recon = True
        recon = bwd(self.model(aug_x))*mask + mask -1
        self.model.recon_only = False ; self.model.seg_only = True
        pred = self.model(fwd(recon))
        """
        pred, recon = validate_inf(self.model, aug_x, tta=None)
        if self.model.recon:
            pred2, _ = validate_inf(self.model, recon, tta=None)
        else:
            recon = aug_x
            pred2 = pred

        # Inverse transform prediction if needed
        pred = bwd(pred) * mask
        pred2 = bwd(pred2) * mask
        recon = bwd(recon) * mask + mask - 1

        return pred, recon, pred2

    def forward(self, x, mask):
        preds = []
        preds2 = []
        recons = []
        if not self.flip_only:
            pred, recon = self.forward_(
                x, mask, lambda x: x, lambda x: x, blur=True
            )  # blur only
            preds.append(pred * mask)
        if not self.blur_only:
            for ai in range(1 if self.flip_only else 2):
                for fwd, bwd in self.augmentations:
                    pred, recon, pred2 = self.forward_(x, mask, fwd, bwd, blur=ai == 1)
                    preds.append(pred)
                    preds2.append(pred2)
                    recons.append(recon)

        return preds, recons, preds2


@torch.no_grad()
def Binary_Entropy(X: torch.Tensor) -> torch.Tensor:
    U = X
    N = X.shape[1]
    U[X <= (1 / N)] = N * X[X <= (1 / N)] / 2
    U[X > (1 / N)] = (
        1 - ((N / 2) * (1 - X[X > (1 / N)]) / (N - 1))
    )  # piece-wise tranform for multiclass cases so that binary entropy peaks at 1/#classes (random decision boundary)
    # U = X ** (np.log(2) / np.log(X.shape[1]))  # power tranform for multiclss cases so that binary entropy peaks at 1/#classes (random decision boundary)
    return -(
        U * torch.log(U).nan_to_num() + (1 - U) * torch.log(1 - U).nan_to_num()
    ) / np.log(2)


@torch.no_grad()
def Entropy(X: torch.Tensor) -> torch.Tensor:
    return (-X * torch.log(X).nan_to_num()).sum(1, keepdim=True) / np.log(X.shape[1])


@torch.no_grad()
def MC_dropout(
    model,
    data,
    mode="seg",
    blur_only=False,
    flip_only=False,
    MC: bool = False,
    small: bool = False,
):
    mask = non_zero_map(data)
    norm = mask.mean(dim=(-3, -2, -1), keepdim=True)
    pred = []
    pred2 = []
    recons = []
    model.recon_only = False
    model.seg_only = True
    model.recon = False
    if not MC:
        if "recon" in mode:
            model.recon_only = False
            model.seg_only = False
            model.recon = True
        pred, recons, pred2 = TTAWrapper(model, blur_only, flip_only, small)(data, mask)
    else:
        for _ in range(20):
            if "recon" in mode:
                model.recon_only = False
                model.seg_only = False
                model.recon = True
                seeds = get_seeds()
                p, recon = validate_inf(model, data, tta=None)
                recon = recon * mask + mask - 1
                pred.append(p * mask)
                model.recon_only = False
                model.seg_only = True
                set_seeds(seeds)
                pred2.append(validate_inf(model, recon, tta=None)[0] * mask)
                recons.append(recon)
            else:
                model.recon_only = False
                model.seg_only = True
                pred.append(validate_inf(model, data, tta=None)[0] * mask)

    model.recon_only = False
    model.seg_only = False
    if "recon" in mode:
        pred2 = torch.stack(pred2, dim=0)
        recons = torch.stack(recons, dim=0)

    return mask, torch.stack(pred, dim=0), recons, pred2


@torch.no_grad()
def DEnsemble(cfg, models, seeds, data, drop_level, mode="recon"):
    mask = non_zero_map(data)
    norm = mask.mean(dim=(-3, -2, -1), keepdim=True)
    pred = []
    seeds = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39] if "recon" in mode else seeds
    seeds = (
        [100, 101, 102, 103, 104, 105, 106, 107, 108, 109] if "seg" in mode else seeds
    )
    for seed in seeds:  # [43, 44] [9, 19, 29, 39, 49, 59, 69, 79, 89, 99]
        # for seed in [43, 44]  if mode=="recon" else seeds:  #
        if "recon" in mode or "seg" in mode:
            model = models[f"DE_{drop_level}{seed}_{'recon' in mode}"].to(device)
        else:
            model = models[f"DE_{seed}"].to(device)
        if "recon" in mode:
            model.recon_only = True
            model.seg_only = False
            model.recon = True
            recon = validate_inf(model, data, tta=None)[1] * mask + mask - 1
            model.recon_only = False
            model.seg_only = True
            pred.append(validate_inf(model, recon, tta=None)[0])
        else:
            model.recon_only = False
            model.seg_only = True
            pred.append(validate_inf(model, data, tta=None)[0])

    return mask, torch.stack(pred, dim=0)


def paired_metrics(inputs, preds_, labels_, metric_values, model, mode, method):
    threshold = not (("consensus" in mode) or ("union" in mode))
    if threshold:
        preds = (
            F.one_hot(preds_.argmax(2).squeeze(2).long(), num_classes=num_classes)
            .permute(0, 1, 5, 2, 3, 4)
            .type(preds_.type())
        )
        if len(labels_.shape) == 5:
            labels__ = (
                F.one_hot(labels_.argmax(1).squeeze(1).long(), num_classes=num_classes)
                .permute(0, 4, 1, 2, 3)
                .type(labels_.type())
            )
        else:
            labels__ = (
                F.one_hot(labels_.argmax(2).squeeze(2).long(), num_classes=num_classes)
                .permute(0, 1, 5, 2, 3, 4)
                .type(labels_.type())
            )
    else:
        preds = (preds_ == 1).type(pred.type())
        labels__ = (labels_ == 1).type(labels.type())
    non_zero = non_zero_map(inputs, norm=False)
    Dice = []
    global_dice = 0
    for ip, pred in enumerate(preds):
        if len(labels_.shape) == 5:
            labels = labels__
        else:
            labels = labels__[ip]
        for labels in preds if "dist" in method else [labels]:
            if "Soft" in method:
                Dice += [soft_dice(pred, labels, non_zero)]
                # global_dice += get_dice(pred, labels, non_zero, merge_classes=True)
            elif "sdice" in method:
                Dice += [surface_dice(pred, labels)]
            elif "dices" in method:
                Dice += [surface_dice(pred, labels, surfd=False)]
            elif "adpl" in method:
                Dice += [added_path_length(pred, labels)]
            elif "SSIM" in method:
                ssim = compute_local_stats(pred * non_zero, labels * non_zero)
                Dice += [
                    (ssim[0] * ssim[1] * ssim[2] * non_zero)
                    .view(pred.shape[0], pred.shape[1], -1)
                    .mean(-1)
                ]
                # global_dice += (ssim[0] * ssim[1] * ssim[2] * non_zero).view(pred.shape[0], -1).mean(-1)
            elif "cdice" in method:
                Dice += [
                    get_dice(
                        pred,
                        labels,
                        non_zero,
                        return_all=False,
                        multiclass=model.multiclass,
                        threshold=False,
                        clean=True,
                        neg=False,
                    )
                ]
            else:
                Dice += [
                    get_dice(
                        pred,
                        labels,
                        non_zero,
                        return_all=False,
                        multiclass=model.multiclass,
                        threshold=False,
                        neg=False,
                    )
                ]
                # global_dice += get_dice(pred, labels, non_zero, return_all=False, multiclass=model.multiclass, threshold=True, merge_classes=True)
    Dice = torch.stack(Dice, dim=-1)  # ;  global_dice /= len(preds)
    # metric_values.add_values(f"Global_dices_paired{method}_" + mode, global_dice)
    for agg in ["mean"]:  # ["min", "max", "prod", "mean"]:
        if "_min" in method:
            reduce_funtion = lambda x, dim: torch.min(x, dim)[0]
        elif "_max" in method:
            reduce_funtion = lambda x, dim: torch.max(x, dim)[0]
        elif "_prod" in method:
            reduce_funtion = lambda x, dim: torch.prod(x, dim)
        else:
            reduce_funtion = torch.mean
        names = ["Dice", "Background"] + class_names
        names = [c + f"_paired{method}_{agg}_" + mode for c in names]
        metric_values.add_values(names[0], reduce_funtion(Dice[:, 1:], -1).mean(-1))
        for ina, name in enumerate(names[1:]):
            metric_values.add_values(name, reduce_funtion(Dice[:, ina], -1))
    names = ["Dice", "Background"] + class_names
    names = [c + f"_paired{method}_var_" + mode for c in names]
    metric_values.add_values(names[0], Dice[:, 1:].mean(-1).var(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, Dice[:, ina].var(-1))

    return metric_values


def get_models(
    cfg: DictConfig,
    seeds: List[int] = [
        1144910809,
        79978407,
        3226386889,
        3354515698,
        2798122666,
        695871337,
        260175065,
        3690725453,
        885920945,
        849732558,
    ],
    dropout_levels: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5],
    model_args: dict = {},
    epoch: int = 99,
):
    models = {}
    cfg.model.recon = False
    cfg.recon_only = False
    for drop_level in [0.0] + dropout_levels:
        cfg.model.res_dropout_prob = drop_level
        # cfg.model.res_dropout_prob_recon = drop_level
        model = LiteSegResNet3D(cfg=cfg, **model_args)
        model = try_load_checkpoint(cfg, model, None, 1144910809, 99, cfg.model_eval)[0]
        model.eval()
        # model.activate_dropout(branch="recon")
        models[f"MC_{drop_level}_{0.0}_{0.0}"] = model  # .to(device)
    cfg.model.res_dropout_prob = 0.0
    cfg.model.recon = False
    cfg.recon_only = False
    for seed in seeds:
        cfg.random_seed = seed
        model = LiteSegResNet3D(cfg=cfg, **model_args)
        model = try_load_checkpoint(cfg, model, None, seed, 99, cfg.model_eval)[0]
        model.eval()
        model.seg_only = True
        models[f"DE_{seed}"] = model  # .to(device)
    seed = 1144910809
    cfg.random_seed = seed
    for seg_or_rec_ in [False]:
        cfg.model.recon = cfg.recon_only = seg_or_rec_
        # for drop_level in [0.2, 0.3]:  #[0.0] + dropout_levels:
        for drop_level in [0.0] + dropout_levels:  #
            # for ep in [9, 19, 29, 39, 49, 59, 69, 79, 89, 99]: #[43, 44]:
            for ep in (
                [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
                if seg_or_rec_
                else [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
            ):  # [43, 44]:
                cfg.model.res_dropout_prob = drop_level
                model = LiteSegResNet3D(cfg=cfg, **model_args)
                model = try_load_checkpoint(cfg, model, None, seed, ep, cfg.model_eval)[
                    0
                ]
                model.eval()
                models[f"DE_{drop_level}_{ep}_{seg_or_rec_}"] = model  # .to(device)
    cfg.model.recon = cfg.recon_only = False
    for drop_level in [0.0] + dropout_levels:
        cfg.model.res_dropout_prob = drop_level
        model = LiteSegResNet3D(cfg=cfg, **model_args)
        model = try_load_checkpoint(cfg, model, None, seed, 99, cfg.model_eval)[0]
        model.eval()
        models[f"DE_{drop_level}_99_False"] = model  # .to(device)

    cfg.random_seed = 1144910809

    return models


@torch.no_grad()
@torch.autocast(DEVICE, enabled=VAL_AMP)
def compute_uq(
    cfg: DictConfig,
    dataloader: torch.utils.data.DataLoader,
    epoch: int,
    run: wandb.run,
    metric_values: MetricStore,
    seeds: List[int] = [
        1144910809,
        79978407,
        3226386889,
        3354515698,
        2798122666,
        695871337,
        260175065,
        3690725453,
        885920945,
        849732558,
    ],
    dropout_levels: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5],
):
    mode = f"{epoch}"
    model = None
    models = get_models(cfg, seeds, dropout_levels, model_args, epoch)
    mc_data, de_data, inputs, targets = [], [], None, None
    img_ids = np.zeros(bs)
    print(len([*models.keys()]))
    for idata, data in tqdm(enumerate(dataloader), total=len(dataloader)):
        data, labels, surface, distance = (
            data["image"].to(device),
            data["label"].to(device),
            data["label_surface"].cpu().numpy(),
            data["label_distance"].cpu().numpy(),
        )
        non_zero = non_zero_map(data, norm=False)
        reduce_axis = tuple(range(2, data.dim()))
        if idata > 2 and False:
            break
        # MC
        if idata == 0:
            inputs = data.clone().cpu()
            targets = labels.clone().cpu()
        seg_or_rec = "seg"
        slide = False
        for blur_only, flip_only, small, MC in [
            (False, True, False, False),
            (False, False, False, True),
        ]:  # , "recon" seg
            for seg_or_rec in (
                ["seg"] if True else ["recon", "recon_dist"]
            ):  # , "seg_dist"
                seg_or_rec_ = seg_or_rec
                for key, model in models.items():
                    model = model.to(device)

                    if "DE" in key or ("recon" in seg_or_rec):  # and not model.recon):
                        continue

                    _, drop_level, latent_drop_level, res_dropout_prob_recon = (
                        key.split("_")
                    )

                    if drop_level == "0.0" and MC:
                        continue

                    #  drop_level = "_".join((drop_level, latent_drop_level, res_dropout_prob_recon))
                    if blur_only:
                        drop_level = f"{drop_level}_blur"
                    elif flip_only:
                        drop_level = (
                            f"{drop_level}_flipsmall" if small else f"{drop_level}_flip"
                        )
                    elif not MC:
                        drop_level = f"{drop_level}_all"

                    if MC:
                        model.activate_dropout()
                    else:
                        model.activate_dropout(False)

                    if idata == 0:
                        print(key, blur_only, flip_only, MC, drop_level)

                    drop_level = f"{drop_level}_slide" if slide else drop_level
                    model.slide = slide

                    torch.cuda.empty_cache()
                    gc.collect()
                    mask, mc_preds_, recons, pred2 = MC_dropout(
                        model,
                        data,
                        mode=seg_or_rec.split("_")[0],
                        blur_only=blur_only,
                        flip_only=flip_only,
                        MC=MC,
                        small=small,
                    )
                    for ext in (
                        [""]
                        if "dist" in seg_or_rec or True
                        else ["", "_union", "_inter", "_logit"]
                    ):
                        seg_or_rec = seg_or_rec_ + ext
                        for mc_preds, seg_or_rec in (
                            zip(
                                [mc_preds_.clone(), pred2.clone()],
                                [seg_or_rec, seg_or_rec + "_2"],
                            )
                            if ("recon" in seg_or_rec and not MC)
                            else zip([mc_preds_.clone()], [seg_or_rec])
                        ):
                            mc_preds = mc_preds * mask

                            if "union" in seg_or_rec:
                                mc_mean = (
                                    F.one_hot(
                                        mc_preds.argmax(2).squeeze(2).long(),
                                        num_classes=num_classes,
                                    )
                                    .permute(0, 1, 5, 2, 3, 4)
                                    .any(0)
                                    .type(mc_preds.type())
                                )
                            elif "inter" in seg_or_rec:
                                mc_mean = (
                                    F.one_hot(
                                        mc_preds.argmax(2).squeeze(2).long(),
                                        num_classes=num_classes,
                                    )
                                    .permute(0, 1, 5, 2, 3, 4)
                                    .all(0)
                                    .type(mc_preds.type())
                                )
                            elif "logit" in seg_or_rec:
                                mc_mean = torch.sigmoid(
                                    torch.log(mc_preds.div_(1 - mc_preds)).mean(0)
                                )
                            else:
                                mc_mean = mc_preds.mean(0)

                            print(seg_or_rec, mc_mean.shape, mc_preds.shape)

                            mc_var = Entropy(mc_mean) * mask
                            binary_mc_var = Binary_Entropy(mc_mean) * mask
                            mc_var2 = mc_preds.var(0) * mask
                            binary_MI = (
                                torch.stack(
                                    [Binary_Entropy(p) for p in mc_preds], dim=0
                                ).mean(0)
                                * mask
                            )
                            MI = (
                                torch.stack([Entropy(p) for p in mc_preds], dim=0).mean(
                                    0
                                )
                                * mask
                            )

                            if idata == 0:
                                mc_data.append(mc_var2.sqrt().cpu())

                            if "recon" in seg_or_rec:
                                for metric in ["dices"]:  # ["dice", "sdice", "adpl"]
                                    metric_values = paired_metrics(
                                        data,
                                        mc_preds,
                                        mc_mean,
                                        metric_values,
                                        model,
                                        mode,
                                        method=f"{metric}MCd_{drop_level}_{seg_or_rec}",
                                    )

                                if not seg_or_rec.split("_")[-1] in ("2", "3"):
                                    for metric in [
                                        "dices"
                                    ]:  # ["dice", "sdice", "adpl"]
                                        metric_values = paired_metrics(
                                            data,
                                            mc_preds,
                                            pred2,
                                            metric_values,
                                            model,
                                            mode,
                                            method=f"{metric}MCd_{drop_level}_{seg_or_rec}_diff",
                                        )

                                    mc_mean2 = pred2.mean(0) * mask
                                    mc_mean3 = mc_mean2

                                    for metric in [
                                        "dices"
                                    ]:  # ["dice", "sdice", "adpl"]
                                        metric_values = paired_metrics(
                                            data,
                                            mc_preds,
                                            mc_mean2,
                                            metric_values,
                                            model,
                                            mode,
                                            method=f"{metric}MCd_{drop_level}_{seg_or_rec}2",
                                        )

                                    mask = non_zero_map(data)
                                    model.activate_dropout(False)
                                    model.recon_only = False
                                    model.seg_only = False
                                    model.recon = True
                                    _, mc_mean2 = validate_inf(model, data, tta=None)
                                    mc_mean2 = mc_mean2 * mask + mask - 1
                                    recon2 = mc_mean2
                                    mc_mean2, _ = validate_inf(
                                        model, mc_mean2, tta=None
                                    )
                                    mc_mean2 = mc_mean2 * mask

                                    for metric in [
                                        "dices"
                                    ]:  # ["dice", "sdice", "adpl"]
                                        metric_values = paired_metrics(
                                            data,
                                            mc_preds,
                                            mc_mean2,
                                            metric_values,
                                            model,
                                            mode,
                                            method=f"{metric}MCd_{drop_level}_{seg_or_rec}3",
                                        )

                                    mask = non_zero_map(data)
                                    model.activate_dropout(False)
                                    model.recon_only = False
                                    model.seg_only = True
                                    model.recon = False
                                    mc_mean4, _ = validate_inf(model, data, tta=None)
                                    mc_mean4 = mc_mean4 * mask

                                    for metric in [
                                        "dices"
                                    ]:  # ["dice", "sdice", "adpl"]
                                        metric_values = paired_metrics(
                                            data,
                                            mc_preds,
                                            mc_mean4,
                                            metric_values,
                                            model,
                                            mode,
                                            method=f"{metric}MCd_{drop_level}_{seg_or_rec}4",
                                        )

                            else:
                                for metric in ["dices"]:  # ["dice", "sdice", "adpl"]
                                    metric_values = paired_metrics(
                                        data,
                                        mc_preds,
                                        mc_mean,
                                        metric_values,
                                        model,
                                        mode,
                                        method=f"{metric}MCd_{drop_level}_{seg_or_rec}",
                                    )

                                mask = non_zero_map(data)
                                model.activate_dropout(False)
                                model.recon_only = False
                                model.seg_only = False
                                model.recon = False
                                mc_mean2, recon = validate_inf(model, data, tta=None)
                                mc_mean2 = mc_mean2 * mask

                                for metric in ["dices"]:  # ["dice", "sdice", "adpl"]
                                    metric_values = paired_metrics(
                                        data,
                                        mc_preds,
                                        mc_mean,
                                        metric_values,
                                        model,
                                        mode,
                                        method=f"{metric}MCd_{drop_level}_{seg_or_rec}2",
                                    )

                            u = 0.05  # ** (np.log(2) / np.log(mc_mean.shape[1]))
                            THRESHOLD = -(
                                u * np.log(u) + (1 - u) * np.log(1 - u)
                            ) / np.log(2)
                            VOL = (binary_mc_var >= THRESHOLD).sum(reduce_axis)
                            VOL_mi = (binary_MI >= THRESHOLD).sum(reduce_axis)
                            MI = MI.mul_(-1).add_(mc_var).sum(dim=reduce_axis)
                            binary_MI = (
                                binary_MI.mul_(-1)
                                .add_(binary_mc_var)
                                .sum(dim=reduce_axis)
                            )
                            mc_var = mc_var.sum(dim=reduce_axis)
                            binary_mc_var = binary_mc_var.sum(dim=reduce_axis)
                            mc_var2 = mc_var2.sum(dim=reduce_axis)

                            if ("seg" in seg_or_rec) or True:
                                names = ["Background"] + class_names
                                names = [
                                    c + f"_MCd_{drop_level}_{seg_or_rec}_" + mode
                                    for c in names
                                ]
                                names = [
                                    f"MCd_{drop_level}_{seg_or_rec}_" + mode
                                ] + names
                                metric_values.add_values(
                                    names[0], binary_mc_var[:, 1:].mean(-1)
                                )
                                for ina, name in enumerate(names[1:]):
                                    metric_values.add_values(
                                        name, binary_mc_var[:, ina]
                                    )
                                metric_values.add_values(
                                    f"Global_MCd_{drop_level}_{seg_or_rec}_" + mode,
                                    mc_var,
                                )

                                names = ["Background"] + class_names
                                names = [
                                    c
                                    + f"_MCd_{drop_level}_{seg_or_rec}_volAveraged_"
                                    + mode
                                    for c in names
                                ]
                                names = [
                                    f"MCd_{drop_level}_{seg_or_rec}_volAveraged_" + mode
                                ] + names
                                binary_mc_var = binary_mc_var / VOL
                                metric_values.add_values(
                                    names[0], binary_mc_var[:, 1:].mean(-1)
                                )
                                for ina, name in enumerate(names[1:]):
                                    metric_values.add_values(
                                        name, binary_mc_var[:, ina]
                                    )
                                metric_values.add_values(
                                    f"Global_MCd_{drop_level}_{seg_or_rec}_volAveraged_"
                                    + mode,
                                    mc_var / (VOL.sum()),
                                )

                                names = ["Background"] + class_names
                                names = [
                                    c + f"_MCd_MI_{drop_level}_{seg_or_rec}_" + mode
                                    for c in names
                                ]
                                names = [
                                    f"MCd_MI_{drop_level}_{seg_or_rec}_" + mode
                                ] + names
                                metric_values.add_values(
                                    names[0], binary_MI[:, 1:].mean(-1)
                                )
                                for ina, name in enumerate(names[1:]):
                                    metric_values.add_values(name, binary_MI[:, ina])
                                metric_values.add_values(
                                    f"Global_MCd_MI_{drop_level}_{seg_or_rec}_" + mode,
                                    MI,
                                )

                                names = ["Background"] + class_names
                                names = [
                                    c
                                    + f"_MCd_MI_{drop_level}_{seg_or_rec}_volAveraged_"
                                    + mode
                                    for c in names
                                ]
                                names = [
                                    f"MCd_MI_{drop_level}_{seg_or_rec}_volAveraged_"
                                    + mode
                                ] + names
                                metric_values.add_values(
                                    names[0], binary_MI[:, 1:].mean(-1)
                                )
                                binary_MI = binary_MI / VOL_mi
                                for ina, name in enumerate(names[1:]):
                                    metric_values.add_values(name, binary_MI[:, ina])
                                metric_values.add_values(
                                    f"Global_MCd_MI_{drop_level}_{seg_or_rec}_volAveraged_"
                                    + mode,
                                    MI / (VOL_mi.sum()),
                                )

                            del binary_mc_var, mc_var, mc_var2, mc_preds, MI
                            gc.collect()

                            model.recon_only = False
                            model.seg_only = True
                            model.recon = False
                            metric_values, _, _, _, _ = batch_stats(
                                data,
                                mc_mean,
                                None,
                                labels,
                                surface,
                                distance,
                                f"{drop_level}_{seg_or_rec}_UQ_meanMC_" + mode,
                                metric_values,
                                None,
                                model,
                                None,
                                None,
                                False,
                                img_ids,
                            )
                            if not "dist" in seg_or_rec:
                                if "recon" in seg_or_rec and not seg_or_rec.split("_")[
                                    -1
                                ] in ("2", "3"):
                                    model.recon_only = False
                                    model.seg_only = True
                                    model.recon = True
                                    metric_values, _, _, _, _ = batch_stats(
                                        data,
                                        mc_mean3,
                                        recon2,
                                        labels,
                                        surface,
                                        distance,
                                        f"{drop_level}_{seg_or_rec}2_UQ_meanMC_"
                                        + mode
                                        + "_2",
                                        metric_values,
                                        None,
                                        model,
                                        None,
                                        None,
                                        False,
                                        img_ids,
                                    )
                                    metric_values, _, _, _, _ = batch_stats(
                                        data,
                                        mc_mean2,
                                        recon2,
                                        labels,
                                        surface,
                                        distance,
                                        f"{drop_level}_{seg_or_rec}2_UQ_meanMC_" + mode,
                                        metric_values,
                                        None,
                                        model,
                                        None,
                                        None,
                                        False,
                                        img_ids,
                                    )
                                    metric_values, _, _, _, _ = batch_stats(
                                        data,
                                        mc_mean4,
                                        recon2,
                                        labels,
                                        surface,
                                        distance,
                                        f"{drop_level}_{seg_or_rec}_UQ_meanMC_"
                                        + mode
                                        + "_2",
                                        metric_values,
                                        None,
                                        model,
                                        None,
                                        None,
                                        False,
                                        img_ids,
                                    )
                                else:
                                    mask = non_zero_map(data)
                                    model.activate_dropout(False)
                                    model.recon_only = False
                                    model.seg_only = False
                                    model.recon = False
                                    mc_mean2, recon = validate_inf(
                                        model, data, tta=None
                                    )
                                    mc_mean2 = mc_mean2 * mask

                                    model.recon_only = False
                                    model.seg_only = True
                                    model.recon = False
                                    metric_values, _, _, _, _ = batch_stats(
                                        data,
                                        mc_mean2,
                                        None,
                                        labels,
                                        surface,
                                        distance,
                                        f"{drop_level}_{seg_or_rec}2_UQ_meanMC_" + mode,
                                        metric_values,
                                        None,
                                        model,
                                        None,
                                        None,
                                        False,
                                        img_ids,
                                    )
                            if idata == 0:
                                print(
                                    metric_values.metrics[
                                        f"Dice_{drop_level}_{seg_or_rec}_UQ_meanMC_"
                                        + mode
                                    ]
                                )
                            del mc_mean
        # DE
        for seg_or_rec__, EP_ in zip(
            ["DE", "seg"],  # , "DE_dist", "seg_dist"],
            [
                "1144910809",
                "99_False",
                "1144910809",
                "99_False",
                "99_False",
                "99_False",
            ],
        ):  # "recon", "30_True",  "DE", "seg", "30_True", "1144910809", "99_False"
            for drop_level in (
                [0.0] + dropout_levels if not ("DE" in seg_or_rec__) else [0.0]
            ):  # if seg_or_rec_=="recon" else [""]: #
                drop_level = f"{drop_level}_"
                EP = drop_level + EP_ if not ("DE" in seg_or_rec__) else EP_
                torch.cuda.empty_cache()
                gc.collect()
                mask, de_preds_ = DEnsemble(
                    cfg,
                    models,
                    seeds,
                    data,
                    drop_level=drop_level,
                    mode=seg_or_rec__,
                )
                for ext in (
                    [""]
                    if "dist" in seg_or_rec__ or True
                    else ["", "_union", "_inter", "_logit"]
                ):
                    seg_or_rec_ = seg_or_rec__ + ext
                    seg_or_rec = drop_level + seg_or_rec_

                    de_preds = de_preds_
                    if "union" in seg_or_rec:
                        de_mean = (
                            F.one_hot(
                                de_preds.argmax(2).squeeze(2).long(),
                                num_classes=num_classes,
                            )
                            .permute(0, 1, 5, 2, 3, 4)
                            .any(0)
                            .type(de_preds.type())
                        )
                    elif "inter" in seg_or_rec:
                        de_mean = (
                            F.one_hot(
                                de_preds.argmax(2).squeeze(2).long(),
                                num_classes=num_classes,
                            )
                            .permute(0, 1, 5, 2, 3, 4)
                            .all(0)
                            .type(de_preds.type())
                        )
                    elif "logit" in seg_or_rec:
                        de_mean = torch.sigmoid(
                            torch.log(de_preds.div_(1 - de_preds)).mean(0)
                        )
                    else:
                        de_mean = de_preds.mean(0)

                    de_var = Entropy(de_mean) * mask
                    binary_de_var = Binary_Entropy(de_mean) * mask
                    de_var2 = de_preds.var(0) * mask
                    binary_MI = (
                        torch.stack([Binary_Entropy(p) for p in de_preds], dim=0).mean(
                            0
                        )
                        * mask
                    )
                    MI = (
                        torch.stack([Entropy(p) for p in de_preds], dim=0).mean(0)
                        * mask
                    )

                    if idata == 0:
                        de_data = de_var2.sqrt().cpu()

                    for metric in ["dices"]:  # ["dice", "sdice", "adpl"]
                        metric_values = paired_metrics(
                            data,
                            de_preds,
                            de_mean,
                            metric_values,
                            models[f"DE_{EP}"],
                            mode,
                            method=f"{metric}DE_{seg_or_rec}",
                        )

                    mask = non_zero_map(data)
                    de_mean2, recon = validate_inf(models[f"DE_{EP}"], data, tta=None)
                    de_mean2 = de_mean2 * mask
                    for metric in ["dices"]:  # ["dice", "sdice", "adpl"]:
                        metric_values = paired_metrics(
                            data,
                            de_preds,
                            de_mean,
                            metric_values,
                            models[f"DE_{EP}"],
                            mode,
                            method=f"{metric}DE_{seg_or_rec}2",
                        )

                    u = 0.05  # ** (np.log(2) / np.log(mc_mean.shape[1]))
                    THRESHOLD = -(u * np.log(u) + (1 - u) * np.log(1 - u)) / np.log(2)
                    VOL = (binary_de_var >= THRESHOLD).sum(reduce_axis)
                    VOL_mi = (binary_MI >= THRESHOLD).sum(reduce_axis)
                    MI = de_var - MI
                    binary_MI = binary_de_var - binary_MI
                    de_var = de_var.sum(dim=reduce_axis)
                    binary_de_var = binary_de_var.sum(dim=reduce_axis)
                    de_var2 = de_var2.sum(dim=reduce_axis)
                    del de_preds

                    names = ["Background"] + class_names
                    names = [c + f"_DE_{seg_or_rec}_" + mode for c in names]
                    names = [f"DE_{seg_or_rec}_" + mode] + names
                    metric_values.add_values(names[0], binary_de_var[:, 1:].mean(-1))
                    for ina, name in enumerate(names[1:]):
                        metric_values.add_values(name, binary_de_var[:, ina])
                    metric_values.add_values(f"Global_DE_{seg_or_rec}_" + mode, de_var)
                    names = ["Background"] + class_names
                    names = [c + f"_DE_volAveraged_{seg_or_rec}_" + mode for c in names]
                    names = [f"DE_volAveraged_{seg_or_rec}_" + mode] + names
                    binary_de_var = binary_de_var / VOL
                    metric_values.add_values(names[0], binary_de_var[:, 1:].mean(-1))
                    for ina, name in enumerate(names[1:]):
                        metric_values.add_values(name, binary_de_var[:, ina])
                    metric_values.add_values(
                        f"Global_DE_volAveraged_{seg_or_rec}_" + mode,
                        de_var / (VOL.sum()),
                    )
                    del de_var

                    names = ["Background"] + class_names
                    names = [c + f"_DE_var_{seg_or_rec}_" + mode for c in names]
                    names = [f"DE_var_{seg_or_rec}_" + mode] + names
                    metric_values.add_values(names[0], de_var2[:, 1:].mean(-1))
                    for ina, name in enumerate(names[1:]):
                        metric_values.add_values(name, de_var2[:, ina])
                    del de_var2

                    binary_MI = binary_MI.sum(dim=reduce_axis)
                    names = ["Background"] + class_names
                    names = [c + f"_DE_binaryMI_{seg_or_rec}_" + mode for c in names]
                    names = [f"DE_binaryMI_{seg_or_rec}_" + mode] + names
                    metric_values.add_values(names[0], binary_MI[:, 1:].mean(-1))
                    for ina, name in enumerate(names[1:]):
                        metric_values.add_values(name, binary_MI[:, ina])
                    metric_values.add_values(
                        f"Global_DE_MI_{seg_or_rec}_" + mode,
                        MI.sum(dim=reduce_axis),
                    )
                    names = ["Background"] + class_names
                    names = [
                        c + f"_DE_binaryMI_volAveraged_{seg_or_rec}_" + mode
                        for c in names
                    ]
                    names = [f"DE_binaryMI_volAveraged_{seg_or_rec}_" + mode] + names
                    binary_MI = binary_MI / VOL_mi
                    metric_values.add_values(names[0], binary_MI[:, 1:].mean(-1))
                    for ina, name in enumerate(names[1:]):
                        metric_values.add_values(name, binary_MI[:, ina])
                    metric_values.add_values(
                        f"Global_DE_MI_volAveraged_{seg_or_rec}_" + mode,
                        MI.sum(dim=reduce_axis) / (VOL_mi).sum(),
                    )
                    del MI

                    metric_values, _, _, _, _ = batch_stats(
                        data,
                        de_mean,
                        None,
                        labels,
                        surface,
                        distance,
                        f"_UQ_meanDE_{seg_or_rec}_" + mode,
                        metric_values,
                        None,
                        models[f"DE_{EP}"],
                        None,
                        None,
                        False,
                        img_ids,
                    )
                    metric_values, _, _, _, _ = batch_stats(
                        data,
                        de_mean2,
                        None,
                        labels,
                        surface,
                        distance,
                        f"_UQ_meanDE_{seg_or_rec}2_" + mode,
                        metric_values,
                        None,
                        models[f"DE_{EP}"],
                        None,
                        None,
                        False,
                        img_ids,
                    )

                    del de_mean
    # break
    return metric_values


def run_1_uq(
    cfg: DictConfig,
    val_loader: DataLoader,
    run: wandb.run,
    epoch: int,
    suffix: str = "_validation",
):
    metric_store = MetricStore()

    cfg.model.res_dropout_prob = 0.0
    cfg.random_seed = 1144910809
    cfg.model.recon = False
    cfg.recon_only = False
    metric_store = compute_uq(cfg, val_loader, epoch, run, metric_store)
    cfg.model.res_dropout_prob = 0.0
    cfg.random_seed = 1144910809
    cfg.model.recon = True
    cfg.recon_only = True
    for drop_level in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        cfg.model.res_dropout_prob = drop_level
        model = LiteSegResNet3D(cfg=cfg, **model_args)
        optimizer = get_optimizer(cfg, model)
        model, optimizer, _ = try_load_checkpoint(
            cfg, model, optimizer, cfg.random_seed, 30, cfg.model_eval
        )
        metric_store = validate(
            cfg,
            model,
            model,
            optimizer,
            val_loader,
            run,
            30,
            save=False,
            mode=f"{drop_level}_30",
            random_seed=cfg.random_seed,
            metric_store=metric_store,
        )

    metric_names = [*metric_store.metrics.keys()]
    table_array = [metric_store.metrics[mname] for mname in metric_names]
    table_array = np.nan_to_num(np.array(table_array)).T
    table = wandb.Table(columns=metric_names, data=table_array)
    run.log({f"{cfg.dataset}_Metrics_{epoch}" + suffix: table})


@hydra.main(config_path=".", config_name="cfg")
def run_uq(cfg: DictConfig):
    wandb.login(key="xxxxxxxxxxxx")
    run = wandb.init(
        entity="xxxxxxxxx",
        project="Unet",
        dir=log_dir,
        name=f"{cfg.dataset} UQ {cfg.model_eval}",
        notes="",
        tags=[],
        config={**cfg.model, **cfg},
        config_include_keys=[],
    )

    _, train_loader_for_val, val_loader = get_loader(
        cfg.dataset, patch=PATCH, fold=cfg.fold
    )
    run_1_uq(cfg, val_loader, run, 49)

    run.finish()
