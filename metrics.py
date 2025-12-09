from typing import Callable, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

from cfg import *
from transforms import extract_surface


def get_corrected_prediction(uncertainty_map, prediction, multiclass):
    uncertainty_map = uncertainty_map > 0.5

    overlap = (uncertainty_map) & (prediction > 0)

    correction = prediction
    correction[overlap] = ~correction[overlap]

    return correction


def get_delineation(
    mc_mean,
    binary_mc_var,
    mc_var,
    binary_MI,
    MI,
    labels,
    non_zero,
    model,
    metric_values,
    mode,
    method="",
):
    gt = mc_mean.argmax(1).squeeze(1) if model.multiclass else mc_mean[:, -1] > 0.5
    gt = F.one_hot(gt.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3)

    U = mc_mean
    N = mc_mean.shape[1] if binary_MI is not None else 2
    U[mc_mean <= (1 / N)] = N * mc_mean[mc_mean <= (1 / N)] / 2
    U[mc_mean > (1 / N)] = 1 - ((N / 2) * (1 - mc_mean[mc_mean > (1 / N)]) / (N - 1))
    error = torch.clamp(
        -(
            labels * torch.log(mc_mean).nan_to_num()
            + (1 - labels) * torch.log(1 - mc_mean).nan_to_num()
        )
        / np.log(2),
        0,
        1,
    )
    Dice = get_dice(
        binary_mc_var,
        error,
        non_zero,
        return_all=False,
        multiclass=model.multiclass,
        threshold=False,
    )
    names = ["Dice", "Background"] + class_names
    names = [c + f"_error_binaryEntAgg{method}_" + mode for c in names]
    metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, Dice[:, ina])
    Dice = get_dice(
        get_corrected_prediction(binary_mc_var, gt, model.multiclass),
        gt,
        non_zero,
        return_all=False,
        multiclass=model.multiclass,
        threshold=True,
    )
    names = ["Dice", "Background"] + class_names
    names = [c + f"_binaryEntAgg{method}_" + mode for c in names]
    metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, Dice[:, ina])
    Dice = get_dice(
        gt * (1 - binary_mc_var)
        + binary_mc_var * (1 - gt)
        + gt * (binary_mc_var == 0).type(gt.type()),
        gt,
        non_zero,
        return_all=False,
        multiclass=model.multiclass,
        threshold=True,
    )
    names = ["Dice", "Background"] + class_names
    names = [c + f"_SoftbinaryEntAgg{method}_" + mode for c in names]
    metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
    for ina, name in enumerate(names[1:]):
        metric_values.add_values(name, Dice[:, ina])
    if binary_MI is not None:
        Dice = get_dice(
            binary_MI,
            error,
            non_zero,
            return_all=False,
            multiclass=model.multiclass,
            threshold=False,
        )
        names = ["Dice", "Background"] + class_names
        names = [c + f"_error_binaryMIAgg{method}_" + mode for c in names]
        metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
        for ina, name in enumerate(names[1:]):
            metric_values.add_values(name, Dice[:, ina])
        Dice = get_dice(
            get_corrected_prediction(binary_MI, gt, model.multiclass),
            error,
            non_zero,
            return_all=False,
            multiclass=model.multiclass,
            threshold=False,
        )
        names = ["Dice", "Background"] + class_names
        names = [c + f"_binaryMIAgg{method}_" + mode for c in names]
        metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
        for ina, name in enumerate(names[1:]):
            metric_values.add_values(name, Dice[:, ina])
        Dice = get_dice(
            gt * (1 - binary_MI)
            + binary_MI * (1 - gt)
            + gt * (binary_MI == 0).type(gt.type()),
            gt,
            non_zero,
            return_all=False,
            multiclass=model.multiclass,
            threshold=True,
        )
        names = ["Dice", "Background"] + class_names
        names = [c + f"_SoftbinaryMIAgg{method}_" + mode for c in names]
        metric_values.add_values(names[0], Dice[:, 1:].mean(-1))
        for ina, name in enumerate(names[1:]):
            metric_values.add_values(name, Dice[:, ina])
    error = torch.clamp(
        -(labels * torch.log(mc_mean).nan_to_num()).sum(1, keepdim=True)
        / np.log(mc_mean.shape[1]),
        0,
        1,
    )
    Dice = get_dice(
        mc_var,
        error,
        non_zero,
        return_all=False,
        multiclass=model.multiclass,
        threshold=False,
    )
    metric_values.add_values(f"{method}_error_EntAgg_" + mode, Dice)
    Dice = get_dice(
        gt * (1 - mc_var)
        + mc_var * (1 - gt)
        + gt * (binary_mc_var == 0).type(gt.type()),
        gt,
        non_zero,
        return_all=False,
        multiclass=model.multiclass,
        threshold=True,
    )
    if MI is not None:
        Dice = get_dice(
            MI,
            error,
            non_zero,
            return_all=False,
            multiclass=model.multiclass,
            threshold=False,
        )
        metric_values.add_values(f"{method}_error_MIAgg_" + mode, Dice)

    return metric_values


def binary_morphology(pred, op="open", ksize=3, device="cuda"):
    """
    Simple binary morphology using 2D/3D conv kernels on GPU.
    mask: (B,1,H,W) or (B,1,D,H,W) float/bool tensor
    op: "open" (erode->dilate) or "close" (dilate->erode)
    """
    dims = pred.ndim - 2  # 2 for 2D, 3 for 3D
    kernel_shape = (pred.size(1), 1) + (ksize,) * dims
    kernel = torch.ones(kernel_shape, device=device)

    pad = ksize // 2
    conv = F.conv3d
    pred = pred.type(kernel.type())

    if op == "open":
        # erode
        eroded = (
            conv(pred, kernel, padding=pad, groups=pred.size(1)) == ksize**dims
        ).type(kernel.type())
        # dilate
        dilated = (conv(eroded, kernel, padding=pad, groups=pred.size(1)) > 0).type(
            kernel.type()
        )
        return dilated

    elif op == "close":
        # dilate
        dilated = (conv(pred, kernel, padding=pad, groups=pred.size(1)) > 0).type(
            kernel.type()
        )
        # erode
        eroded = (
            conv(dilated, kernel, padding=pad, groups=pred.size(1)) == ksize**dims
        ).type(kernel.type())
        return eroded

    else:
        raise ValueError("Unknown op")


def clean_segmentation_masks(pred, label, ksize=3):
    pred = binary_morphology(pred, "open", ksize, device)
    pred = binary_morphology(pred, "close", ksize, device)
    label = binary_morphology(label, "open", ksize, device)
    label = binary_morphology(label, "close", ksize, device)
    return pred, label


def surface_dice(
    pred, label, tolerance=1, ksize=3, neg: bool = True, surfd: bool = True
):
    """
    Surface Dice (sDice) with pre-cleaning using binary opening + closing.
    pred, label: binary masks (B,1,H,W) or (B,1,D,H,W), float/bool
    tolerance: distance tolerance in voxels
    """

    # Morphological cleaning
    # pred, label = clean_segmentation_masks(pred, label, ksize=ksize)

    # Extract surfaces
    pred_surface = extract_surface(pred, ksize)
    label_surface = extract_surface(label, ksize)

    # Dilate surfaces for tolerance matching
    kernel_shape = (pred.size(1), 1) + (2 * tolerance + 1,) * (pred.ndim - 2)
    kernel = torch.ones(kernel_shape, device=device)

    conv = F.conv3d

    pred_dil = (
        conv(pred_surface, kernel, padding=tolerance, groups=pred.size(1)) > 0
    ).type(kernel.type())
    label_dil = (
        conv(label_surface, kernel, padding=tolerance, groups=pred.size(1)) > 0
    ).type(kernel.type())

    # Matches
    pred_match = (pred_surface * label_dil).sum(dim=list(range(2, pred.ndim)))
    label_match = (label_surface * pred_dil).sum(dim=list(range(2, pred.ndim)))

    pred_total = pred_surface.sum(dim=list(range(2, pred.ndim))) + 1e-8
    label_total = label_surface.sum(dim=list(range(2, pred.ndim))) + 1e-8

    if not surfd:
        sds = 0.5 * (pred_match / pred_total + label_match / label_total)
    else:
        sds = label_surface * pred_surface
        sds = (
            2
            * sds.sum(list(range(2, pred.ndim)))
            / (
                pred_surface.sum(dim=list(range(2, pred.ndim)))
                + label_surface.sum(dim=list(range(2, pred.ndim)))
                + 1
            )
        )

    if neg:
        xs = (label).sum(dim=tuple(range(2, label.dim())))
        ys = (pred).sum(dim=tuple(range(2, label.dim())))
        both = torch.logical_and(xs > 0, ys > 0)
        only_y = torch.logical_and(ys > 0, xs == 0)
        only_x = torch.logical_and(xs > 0, ys == 0)
        sds[
            torch.logical_and(pred_match == 0, both)
        ] = (
            -2
        )  # prediction at the wrong place => both false negative and false positive
        sds[torch.logical_and(pred_match == 0, only_y)] = -0.5  # false negative
        sds[torch.logical_and(pred_match == 0, only_x)] = -1  # false positive
        sds[torch.logical_and(xs == 0, ys == 0)] = 2  # True negative

    return sds


def added_path_length(pred, label, ksize=3):
    """
    Compute added path length (APL) for masks.
    pred, label: (B, C, H, W) or (B, C, D, H, W)
    """
    # Extract surfaces
    pred_surface = extract_surface(pred, ksize)
    label_surface = extract_surface(label, ksize)

    # APL per batch and channel
    apl = (label_surface - pred_surface).clamp(0, 1).sum(dim=list(range(2, pred.ndim)))

    # Normalize by ground truth surface length (optional)
    # apl_norm = apl / (label_surface.sum(dim=list(range(2, pred.ndim))) + 1e-8)
    return apl  # / (label_surface.sum(dim=list(range(2, pred.ndim))) + 1e-8)


def get_dice(
    x: torch.Tensor,
    y: torch.Tensor,
    non_zero_map: Union[torch.Tensor, int] = 1,
    return_all: bool = False,
    multiclass: bool = False,
    merge_classes: bool = False,
    threshold: bool = True,
    clean: bool = False,
    neg: bool = True,
):
    shape = tuple(range(x.dim()))
    if threshold:
        x = x.argmax(1).squeeze(1)
        x = F.one_hot(x.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3)
        y = y.argmax(1).squeeze(1)
        y = F.one_hot(y.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3)
    if clean:
        x, y = clean_segmentation_masks(x, y)
    reduce_axes = shape[2:]
    if merge_classes:
        reduce_axes = shape[1:]
        x = x[:, 1:]
        y = y[:, 1:]
    union = (
        torch.logical_or((y * non_zero_map) == 1, (x * non_zero_map) == 1)
        .float()
        .sum(dim=reduce_axes)
    )
    intersection = (
        torch.logical_and((y * non_zero_map) == 1, (x * non_zero_map) == 1)
        .float()
        .sum(dim=reduce_axes)
    )
    Dice = (2.0 * intersection) / (intersection + union)

    xs = (x * non_zero_map).sum(dim=reduce_axes)
    ys = (y * non_zero_map).sum(dim=reduce_axes)
    both = torch.logical_and(xs > 0, ys > 0)
    only_y = torch.logical_and(ys > 0, xs == 0)
    only_x = torch.logical_and(xs > 0, ys == 0)
    Dice[
        torch.logical_and(intersection == 0, both)
    ] = -2  # prediction at the wrong place => both false negative and false positive
    Dice[torch.logical_and(intersection == 0, only_y)] = -0.5  # false negative
    Dice[torch.logical_and(intersection == 0, only_x)] = -1  # false positive
    Dice[union == 0] = 2  # True negative

    if not neg:
        Dice = torch.clamp(Dice, 0, 1)

    if return_all:
        return Dice, intersection, union
    else:
        return Dice
