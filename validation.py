import gc
import os
import time

import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from skimage.segmentation import find_boundaries
from tqdm import tqdm
from unet_model import gaussian_kernel

from cfg import *
from metrics import added_path_length, get_delineation, surface_dice
from plot_utils import *
from utils import *


# define inference method
def inference(model, input):
    def _compute(input):
        return sliding_window_inference(
            inputs=input,
            roi_size=p_size,
            sw_batch_size=vbs,
            predictor=model,
            mode="gaussian",
            overlap=0.5,
        )

    if VAL_AMP:
        with torch.autocast("cuda"):
            return _compute(input)
    else:
        return _compute(input)


@torch.no_grad()
def sliding_window_inference_depth_multitask(
    model, volume, window_size, stride, tta=None
):
    """
    Multi-task sliding-window inference along depth.
    Model outputs both segmentation logits and regression map.

    Args:
        model: nn.Module returning dict {"seg": logits, "reg": map}
               logits shape [B, C, D, H, W], reg shape [B, 1, D, H, W]
        volume: input tensor [1, C, D, H, W]
        window_size: int, number of slices per window
        stride: int, step along depth (< window_size for overlap)
        tta: whether to use simple flip TTA
    Returns:
        seg_mask: [1,1,D,H,W] hard segmentation
        seg_probs: [1,C,D,H,W] soft segmentation probs
        reg_map: [1,1,D,H,W] continuous regression output
    """
    B, C, H, W, D = volume.shape

    mask = (volume > -1).any(1).unsqueeze(1).type(volume.type())
    reduce_ax = tuple(range(2, volume.dim()))
    maskn = mask / mask.mean(dim=reduce_ax, keepdim=True)
    mean = torch.mean(volume * maskn, dim=reduce_ax, keepdim=True)
    std = (volume - mean) ** 2
    std = torch.mean(std * maskn, dim=reduce_ax, keepdim=True)
    std = torch.sqrt(std + 1e-6)

    # Accumulators
    seg_acc = torch.zeros((B, model.output_classes, H, W, D), device=device)
    reg_acc = torch.zeros((B, 1, H, W, D), device=device)
    weight_acc = torch.zeros((B, 1, H, W, D), device=device)

    # Gaussian weighting (depth axis only)
    z = torch.arange(window_size, device=device)
    center = (window_size - 1) / 2
    gauss = torch.exp(-0.5 * ((z - center) / (0.3 * window_size)) ** 2)
    gauss = gauss / gauss.max()
    gauss = gauss.view(1, 1, 1, 1, window_size)

    # Sliding along depth
    for start in range(0, D - window_size + 1, stride):
        end = start + window_size
        patch = volume[..., start:end]

        preds, recons = [], []
        # TTA augmentations
        if tta is not None:
            augments = tta
        else:
            augments = [(lambda x: x, lambda x: x)]

        for fwd_aug, bckw_aug in augments:
            p_in = fwd_aug(patch)
            pred, recon = model(p_in, norm=(mean, std, fwd_aug(mask[..., start:end])))
            # invert aug
            pred = bckw_aug(pred)
            recon = bckw_aug(recon)

            preds.append(pred)
            recons.append(recon)

        # Average across TTA
        preds = torch.stack(preds, dim=0)  # [N_aug, B, C, D_win, H, W]
        recons = torch.stack(recons, dim=0)  # [N_aug, B, 1, D_win, H, W]

        # Apply Gaussian depth weighting
        preds = preds.mean(0) * gauss
        recons = recons.mean(0) * gauss

        # Accumulate
        seg_acc[..., start:end] += preds
        reg_acc[..., start:end] += recons
        weight_acc[..., start:end] += gauss

    # Normalize
    pred = seg_acc / (weight_acc + 1e-8)
    recon = reg_acc / (weight_acc + 1e-8)
    recon = recon * std + mean
    recon = torch.clamp(recon, -0.99, 1) * mask + mask - 1

    return pred * mask, recon


@torch.no_grad()
@torch.autocast(DEVICE, enabled=VAL_AMP)
def validate_inf(model, val_inputs, tta=None):
    slide = model.slide
    if recon_only and PATCH:
        model.recon_only = True
        model.seg_only = False
        val_recon = inference(model, val_inputs)  # [0]
        model.recon_only = False
        model.seg_only = True
        val_outputs = inference(model, val_inputs)
    elif slide:
        augmentations = [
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
        kernel = gaussian_kernel(11, 1.0, 4 if DATASET == "Brats" else 1).to(device)

        def blur_(x):
            mask = (x > -1).any(1).unsqueeze(1).type(x.type())
            x = F.conv3d(x, kernel, padding=5, groups=x.size(1))
            return x * mask + mask - 1

        augmentations = [(lambda u: blur_(x(u)), y) for x, y in augmentations]

        model.recon_only = False
        model.seg_only = False
        val_outputs, val_recon = sliding_window_inference_depth_multitask(
            model, val_inputs, window_size=64, stride=8, tta=None
        )
    else:
        # model.recon_only = False ; model.seg_only = False
        if VAL_AMP:
            with torch.autocast("cuda"):
                model = model.half().to(device)
                val_outputs, val_recon = model(val_inputs)
        else:
            val_outputs, val_recon = None, None
            if model.recon_only:
                val_recon = model(val_inputs)
            elif model.seg_only:
                val_outputs = model(val_inputs)
            else:
                val_outputs, val_recon = model(val_inputs)

    non_zero_map = (val_inputs > -1).any(1).unsqueeze(1).type(val_inputs.type())
    if val_outputs is not None:
        val_outputs = val_outputs * non_zero_map
    if val_recon is not None:
        val_recon = val_recon * non_zero_map - (1 - non_zero_map)

    return (val_outputs, val_recon)


def nomalize(x, non_zero):
    reduce_axis = tuple(range(2, x.dim()))
    mean = (x * non_zero).sum(reduce_axis, keepdim=True) / non_zero.sum(
        reduce_axis, keepdim=True
    )
    x = x - (mean * non_zero)
    std = ((x**2) * non_zero).sum(reduce_axis, keepdim=True) / non_zero.sum(
        reduce_axis, keepdim=True
    )
    std = std**0.5
    x = x * (non_zero / std + 1 - non_zero)

    return x


@torch.no_grad()
@torch.autocast(DEVICE, enabled=VAL_AMP)
def batch_stats(
    val_inputs,
    val_outputs,
    val_recon,
    val_labels,
    val_surface,
    val_distance,
    mode,
    metric_values,
    dice_metric,
    model,
    optim,
    model_org,
    save,
    img_ids,
    skip_recon=False,
):
    shape = tuple(range(val_inputs.dim()))

    non_zero_map = (val_inputs > -1).all(1).unsqueeze(1).type(val_inputs.type())
    metric_values.add_values("Foreground_" + mode, non_zero_map.mean(dim=shape[1:]))

    Dice, intersection, union = get_dice(
        val_outputs,
        val_labels,
        non_zero_map,
        return_all=True,
        multiclass=model.multiclass,
        threshold=True,
    )

    names = ["Background"] + class_names
    names = [c + "_dice_" + mode for c in names]
    metric_values.add_values("Dice_" + mode, Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names):
        metric_values.add_values(name, Dice[:, ina])

    val_1 = F.one_hot(
        val_outputs.argmax(1).squeeze(1).long(), num_classes=num_classes
    ).permute(0, 4, 1, 2, 3)
    Dice = surface_dice(val_1 * non_zero_map, val_labels * non_zero_map)
    names = ["Background"] + class_names
    names = [c + "_sdice_" + mode for c in names]
    metric_values.add_values("sDice_" + mode, Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names):
        metric_values.add_values(name, Dice[:, ina])
    Dice = surface_dice(val_1 * non_zero_map, val_labels * non_zero_map, surfd=False)
    names = ["Background"] + class_names
    names = [c + "_dices_" + mode for c in names]
    metric_values.add_values("Dices_" + mode, Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names):
        metric_values.add_values(name, Dice[:, ina])

    Dice = added_path_length(val_1, val_labels, ksize=3)
    names = ["Background"] + class_names
    names = [c + "_adpl_" + mode for c in names]
    metric_values.add_values("ADPL_" + mode, Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names):
        metric_values.add_values(name, Dice[:, ina])

    U = val_outputs
    N = val_outputs.shape[1]
    U[val_outputs <= (1 / N)] = N * val_outputs[val_outputs <= (1 / N)] / 2
    U[val_outputs > (1 / N)] = (
        1 - ((N / 2) * (1 - val_outputs[val_outputs > (1 / N)]) / (N - 1))
    )  # piece-wise tranform for multiclass cases so that binary entropy peaks at 1/#classes (random decision boundary)
    Dice = (
        -non_zero_map
        * (U * torch.log(U).nan_to_num() + (1 - U) * torch.log(1 - U).nan_to_num())
        / np.log(2)
    )
    Dice = Dice.mean(tuple(range(2, Dice.dim())))
    names = ["Background"] + class_names
    names = [c + f"_uncertainty_" + mode for c in names]
    names = [f"Uncertainty_" + mode] + names
    metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, Dice[:, ina])
    Dice = (-val_outputs * torch.log(val_outputs).nan_to_num() * non_zero_map).sum(
        1, keepdim=True
    ) / np.log(val_outputs.shape[1])  # prediction entrropy
    Dice = Dice.mean(tuple(range(1, Dice.dim())))
    metric_values.add_values(f"Global_uncertainty_" + mode, Dice)

    IoU = (intersection / (union + 1e-6)).nan_to_num()
    names = ["Background"] + class_names
    names = [c + "_iou_" + mode for c in names]
    names = ["IoU_" + mode] + names
    metric_values.add_values(names[0], IoU[:, 1:].mean(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, IoU[:, ina])

    UmI = (union - intersection).nan_to_num()
    names = ["Background"] + class_names
    names = [c + "_umi_" + mode for c in names]
    names = ["UmI_" + mode] + names
    metric_values.add_values(names[0], UmI[:, 1:].mean(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, UmI[:, ina])

    val_1 = (
        val_outputs.argmax(1).squeeze(1)
        if model.multiclass
        else val_outputs[:, -1] > 0.5
    )
    val_1 = F.one_hot(val_1.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3)
    val_1 = (val_1 * non_zero_map).type(val_labels.type())
    pred_surface = find_boundaries(
        val_1.cpu().numpy().astype(bool), mode="inner"
    ) & non_zero_map.cpu().numpy().astype(bool)
    Dice, intersection, union = get_dice(
        val_outputs,
        val_labels,
        non_zero_map,
        return_all=True,
        multiclass=model.multiclass,
        merge_classes=True,
    )
    vol = val_1.sum(dim=shape[2:])
    names = ["Background"] + class_names
    names = [c + "_pred_vol_" + mode for c in names]
    for ina, name in enumerate(names):
        metric_values.add_values(name, vol[:, ina])
    metric_values.add_values("Global_pred_vol_" + mode, val_1[:, 1:].sum(dim=shape[1:]))
    surf = val_surface * non_zero_map
    reduced_surf = surf.sum(shape[2:])
    names = ["Background"] + class_names
    names = [c + "_surface_" + mode for c in names]
    for ina, name in enumerate(names):
        metric_values.add_values(name, reduced_surf[:, ina])
    metric_values.add_values("Global_surface_" + mode, surf[:, 1:].sum(shape[1:]))
    surf = pred_surface
    reduced_surf = surf.sum(shape[2:])
    names = ["Background"] + class_names
    names = [c + "_pred_surface_" + mode for c in names]
    for ina, name in enumerate(names):
        metric_values.add_values(name, reduced_surf[:, ina])
    metric_values.add_values("Global_pred_surface_" + mode, surf[:, 1:].sum(shape[1:]))

    names = ["Background"] + class_names
    names = [c + "_vol_" + mode for c in names]
    for ina, name in enumerate(names):
        metric_values.add_values(name, val_labels[:, ina].sum(dim=shape[1:-1]))
    metric_values.add_values("Global_vol_" + mode, val_labels[:, 1:].sum(dim=shape[1:]))

    val_outputs_ = model.dice_metric(val_inputs, val_outputs, val_labels)
    metric_values.add_values("Soft_Dice_" + mode, val_outputs_[:, 1:].mean(-1))
    names = ["Background"] + class_names
    names = [c + "_Soft_Dice_" + mode for c in names]
    for ina, name in enumerate(names):
        metric_values.add_values(name, val_outputs_[:, ina])
    del val_outputs_

    if (model.recon or recon_only and not skip_recon) and (val_recon is not None):
        val_recon_ = val_recon
        mode_ = mode
        for ii in range(val_recon.size(1)):
            val_recon = val_recon  # [:,ii].unsqueeze(1)
            mode = f"{ii}_{mode_}"
            with torch.autocast("cuda"):
                val_outputs_ = compute_local_stats(
                    val_recon, val_inputs, plot=False
                )  # (val_recon[:,:4], POOL(val_inputs))
            # val_outputs_ = val_outputs_ * non_zero_map
            metric_values.add_values("SSIM_lum_" + mode, val_outputs_[0])
            metric_values.add_values("SSIM_cont_" + mode, val_outputs_[1])
            metric_values.add_values("SSIM_struct_" + mode, val_outputs_[2])
            metric_values.add_values(
                "SSIM_" + mode, (val_outputs_[0] * val_outputs_[1] * val_outputs_[2])
            )

            mse_values = model.mse(
                val_recon, val_inputs, val_labels, reduction="none", evaluating=True
            )
            mse_values, mse_values_masked = mse_values
            mse_values = mse_values * non_zero_map
            metric_values.add_values("MSE_" + mode, mse_values.sum(dim=shape[1:]))
            normalized_recon = nomalize(val_recon, non_zero_map)
            val_outputs_ = F.mse_loss(normalized_recon, val_inputs, reduction="none")
            val_outputs_ = val_outputs_ * non_zero_map
            metric_values.add_values("NMSE_" + mode, val_outputs_.sum(dim=shape[1:]))
            mse_values, mse_values_masked = model.mse(
                F.conv3d(
                    val_inputs,
                    gaussian_kernel(11, 1.0, val_inputs.size(1)).to(device),
                    padding=5,
                    groups=val_inputs.size(1),
                ),
                val_inputs,
                val_labels,
                reduction="none",
                evaluating=True,
            )
            mse_values = mse_values * non_zero_map
            metric_values.add_values("MSE_blur_" + mode, mse_values.sum(dim=shape[1:]))

        val_recon_ = val_recon
        mode = mode_

        del mse_values, mse_values_masked
        gc.collect()

    if not save or True:
        img_ids = np.arange(len(val_inputs)) + img_ids[-1]
        metric_values.add_values("ids_" + mode, img_ids)

    return metric_values, dice_metric, img_ids, pred_surface, None


def log_dice(metric_values, dice_metric, mode):
    # Mean dice
    metrics_names = ["Background"] + class_names
    metrics_names = ["Dice_" + mode] + [m + "_dice_" + mode for m in metrics_names]
    metrics_dict = {metrics_names[0]: np.mean(metric_values.metrics[metrics_names[0]])}
    for ii, metric_name in enumerate(metrics_names[1:]):
        metrics_dict = {
            **metrics_dict,
            metric_name: np.mean(metric_values.metrics[metric_name]),
        }

    return metric_values, metrics_dict, dice_metric


@torch.no_grad()
@torch.autocast(DEVICE, enabled=VAL_AMP)
def compute_diff(
    val_inputs,
    val_outputs,
    val_outputs2,
    val_recon,
    val_recon2,
    val_labels,
    val_surface1,
    val_distance1,
    val_surface2,
    val_distance2,
    mode,
    metric_values,
    model,
):
    try:
        shape = tuple(range(val_inputs.dim()))
        non_zero_map = (val_inputs > -1).all(1).unsqueeze(1).type(val_inputs.type())
        val_2 = (
            val_outputs2.argmax(1).squeeze(1)
            if model.multiclass
            else val_outputs2[:, -1] > 0.5
        )
        val_2 = F.one_hot(val_2.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3)
        val_2 = (val_2).type(val_labels.type())
        Dice, intersection, union = get_dice(
            val_outputs,
            val_2,
            non_zero_map,
            return_all=True,
            multiclass=model.multiclass,
            threshold=True,
            clean=False,
        )
        names = ["Background"] + class_names
        names = [c + "_dice_" + mode for c in names]
        metric_values.add_values("Dice_" + mode, Dice[:, 1:].mean(-1))
        for ina, name in enumerate(names):
            metric_values.add_values(name, Dice[:, ina])

        val_1 = F.one_hot(
            val_outputs.argmax(1).squeeze(1).long(), num_classes=num_classes
        ).permute(0, 4, 1, 2, 3)
        Dice = surface_dice(val_1 * non_zero_map, val_2 * non_zero_map)
        names = ["Background"] + class_names
        names = [c + "_sdice_" + mode for c in names]
        metric_values.add_values("sDice_" + mode, Dice[:, 1:].mean(-1))
        for ina, name in enumerate(names):
            metric_values.add_values(name, Dice[:, ina])

        Dice = added_path_length(val_1 * non_zero_map, val_2 * non_zero_map, ksize=3)
        names = ["Background"] + class_names
        names = [c + "_adpl_" + mode for c in names]
        metric_values.add_values("ADPL_" + mode, Dice[:, 1:].mean(-1))
        for ina, name in enumerate(names):
            metric_values.add_values(name, Dice[:, ina])

        X = (val_outputs + val_outputs2) / 2
        X *= non_zero_map
        ent = (-X * torch.log(X).nan_to_num()).sum(1, keepdim=True) / np.log(X.shape[1])
        metric_values.add_values("Global_entropy_" + mode, ent.sum(dim=shape[1:]))
        U = X
        N = X.shape[1]
        U[X <= (1 / N)] = N * X[X <= (1 / N)] / 2
        U[X > (1 / N)] = 1 - ((N / 2) * (1 - X[X > (1 / N)]) / (N - 1))
        binary_ent = -(
            U * torch.log(U).nan_to_num() + (1 - U) * torch.log(1 - U).nan_to_num()
        ) / np.log(2)
        names = ["Background"] + class_names
        names = [c + "_binary_entropy_" + mode for c in names]
        metric_values.add_values(
            "Binary_entropy_" + mode, binary_ent[:, 1:].sum(dim=shape[2:]).mean(1)
        )
        for ina, name in enumerate(names):
            metric_values.add_values(name, binary_ent[:, ina].sum(dim=shape[1:-1]))

        metric_values = get_delineation(
            X,
            binary_ent,
            ent,
            None,
            None,
            val_labels,
            non_zero_map,
            model,
            metric_values,
            mode,
            method="Diff",
        )

        del X, ent, binary_ent
        if val_recon2 is not None:
            val_recon2_ = val_recon2
            mode_ = mode
            for ii in range(val_recon2.size(1)):
                mode = f"{ii}_{mode_}"
                val_recon2 = val_recon2_  # [:, ii].unsqueeze(1)
                normalized_recon = nomalize(val_recon, non_zero_map)
                normalized_recon2 = nomalize(val_recon2, non_zero_map)
                val_outputs_ = F.mse_loss(
                    normalized_recon, normalized_recon2, reduction="none"
                )
                val_outputs_ = val_outputs_ * non_zero_map
                metric_values.add_values(
                    "NMSE_" + mode, val_outputs_.sum(dim=shape[1:])
                )
                val_outputs_ = F.mse_loss(val_recon, val_recon2, reduction="none")
                val_outputs_ = val_outputs_ * non_zero_map
                metric_values.add_values("MSE_" + mode, val_outputs_.sum(dim=shape[1:]))

                val_1 = (
                    val_outputs.argmax(1).squeeze(1)
                    if model.multiclass
                    else val_outputs[:, -1] > 0.5
                )
                val_1 = F.one_hot(val_1.long(), num_classes=num_classes).permute(
                    0, 4, 1, 2, 3
                )
                union = ((val_1 * non_zero_map) == 1) | ((val_2 * non_zero_map) == 1)
                intersection = ((val_1 * non_zero_map) == 1) & (
                    (val_2 * non_zero_map) == 1
                )
                disagreement = (union & (~intersection)).type(val_outputs_.type())
                axes = [1] * len(val_outputs.shape)
                axes[1] = val_outputs.shape[1]
                val_outputs_ = val_outputs_.max(1, keepdim=True)[0].repeat(*axes)
                correction = non_zero_map.sum(dim=shape[1:]) / disagreement[:, 1:].sum(
                    dim=shape[1:]
                )
                Disagreement = (
                    (correction - 1)
                    * (val_outputs_ * disagreement)[:, 1:].sum(dim=shape[1:])
                    / (val_outputs_ * (1 - disagreement))[:, 1:].sum(dim=shape[1:])
                )
                metric_values.add_values(
                    "Global_MSE_disagreement_" + mode, Disagreement
                )
                correction = non_zero_map.sum(dim=shape[2:]) / disagreement.sum(
                    dim=shape[2:]
                )
                Disagreement = (
                    (correction - 1)
                    * (val_outputs_ * disagreement).sum(dim=shape[2:])
                    / (val_outputs_ * (1 - disagreement)).sum(dim=shape[2:])
                )
                names = ["Background"] + class_names
                names = [c + "_mse_disagreement_" + mode for c in names]
                metric_values.add_values(
                    "MSE_disagreement_" + mode, Disagreement[:, 1:].mean(1)
                )
                for ina, name in enumerate(names):
                    metric_values.add_values(name, Disagreement[:, ina])
                del val_outputs_, disagreement
                val_outputs_ = compute_local_stats(val_recon, val_recon2, plot=True)
                metric_values.add_values(
                    "SSIM_lum_" + mode,
                    (val_outputs_[0] * non_zero_map).sum(dim=shape[1:]),
                )
                metric_values.add_values(
                    "SSIM_cont_" + mode,
                    (val_outputs_[1] * non_zero_map).sum(dim=shape[1:]),
                )
                metric_values.add_values(
                    "SSIM_struct_" + mode,
                    (val_outputs_[2] * non_zero_map).sum(dim=shape[1:]),
                )
                metric_values.add_values(
                    "SSIM_" + mode,
                    (
                        val_outputs_[0]
                        * val_outputs_[1]
                        * val_outputs_[2]
                        * non_zero_map
                    ).sum(dim=shape[1:]),
                )
            val_recon2 = val_recon2_
            mode = mode_

        Dice, intersection, union = get_dice(
            val_outputs,
            val_2,
            non_zero_map,
            return_all=True,
            multiclass=model.multiclass,
            merge_classes=True,
        )
        UmI = (union - intersection).nan_to_num()
        IoU = (intersection / (union + 1e-6)).nan_to_num()
        metric_values.add_values("Global_dice_" + mode, Dice)
        metric_values.add_values("Global_iou_" + mode, IoU)
        metric_values.add_values("Global_umi_" + mode, UmI)
    except Exception as err:
        print(err)
        raise
    return metric_values


@torch.no_grad()
@torch.autocast(DEVICE, enabled=VAL_AMP)
def validate(
    cfg,
    model_org,
    model_eval,
    optim,
    val_loader,
    run,
    epoch,
    mode="validation",
    random_seed=0,
    save=True,
    dice_metric=dice_metric,
    dice_metric2=dice_metric2,
    metric_store=None,
):
    print(f"Eval {mode}")
    metric_values = MetricStore() if metric_store is None else metric_store
    model = model_eval
    model.load_state_dict(model_org.state_dict())
    model = model.eval().to(device)  # ; POOL = nn.AvgPool3d(kernel_size=2, stride=2)
    model.slide = False  # True

    if (not mode == "training") and save:
        ckp = {
            "model": model_org.float().state_dict(),
            "model_args": model_args,
            "epoch": epoch,
            "random_seed": random_seed,
        }
        suffix = ""
        torch.save(
            ckp,
            os.path.join(
                root_dir,
                f"models/model_{cfg.dataset}_{cfg.random_seed}_{epoch}_{model.res_dropout_prob}_{model.res_dropout_prob_recon}_{model.dropout_prob}_{model.recon}_{cfg.recon_only}{suffix}.pth",
            ),
        )

    val_start = time.time()
    img_ids = np.zeros(bs)
    pbar = tqdm(enumerate(val_loader), total=len(val_loader))
    for iv, val_data in pbar:
        torch.cuda.empty_cache()
        gc.collect()
        val_inputs, val_labels, val_surface, val_distance = (
            val_data["image"].to(device),
            val_data["label"].to(device),
            val_data["label_surface"].cpu().numpy(),
            val_data["label_distance"].cpu().numpy(),
        )
        val_outputs, val_recon = validate_inf(model, val_inputs)
        metric_values, dice_metric, img_ids, val_surface1, val_distance1 = batch_stats(
            val_inputs,
            val_outputs,
            val_recon,
            val_labels,
            val_surface,
            val_distance,
            mode,
            metric_values,
            dice_metric,
            model,
            optim,
            model_org,
            save,
            img_ids,
        )

        vq_losses = model.vq
        if vq_losses is not None:
            metric_values.add_values("VQ-mean_" + mode, vq_losses.mean(0))
            names = [f"VQ-{i}_" + mode for i in range(len(vq_losses))]
            for ina, name in enumerate(names):
                metric_values.add_values(name, vq_losses[ina])
            del vq_losses

        if model.recon:
            orig_val_recon = val_recon
            orig_val_outputs = val_outputs
            val_outputs2, val_recon2 = validate_inf(model, val_recon)
            metric_values, dice_metric2, _, val_surface2, val_distance2 = batch_stats(
                val_inputs,
                val_outputs2,
                val_recon2,
                val_labels,
                val_surface,
                val_distance,
                mode + "_2",
                metric_values,
                dice_metric2,
                model,
                optim,
                model_org,
                save,
                img_ids,
            )
            metric_values = compute_diff(
                val_inputs,
                orig_val_outputs,
                val_outputs2,
                orig_val_recon,
                val_recon2,
                val_labels,
                val_surface1,
                val_distance1,
                val_surface2,
                val_distance2,
                "diff_2_" + mode,
                metric_values,
                model,
            )
            metric_values, dice_metric2, _, val_surface2, val_distance2 = batch_stats(
                val_inputs,
                (val_outputs2 + orig_val_outputs) / 2,
                val_recon2,
                val_labels,
                val_surface,
                val_distance,
                mode + "_3",
                metric_values,
                dice_metric2,
                model,
                optim,
                model_org,
                save,
                img_ids,
            )
        # break

    metric_values, metrics_dict, dice_metric = log_dice(
        metric_values, dice_metric, mode
    )
    metrics_dict2 = {}
    if model.recon:
        metric_values, metrics_dict2, dice_metric2 = log_dice(
            metric_values, dice_metric2, mode + "_2"
        )

    plot_outputs(val_loader, model, metric_values, epoch, run, mode=mode)

    run.log({**metrics_dict, **metrics_dict2}, step=epoch)
    print(f"Validation time: {time.time() - val_start}")
    del model

    return metric_store
