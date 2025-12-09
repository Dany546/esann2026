import random
from typing import List, Union

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike

from cfg import *
from metrics import get_dice

get_dice = get_dice


def get_seeds():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )


def set_seeds(seeds):
    random.setstate(seeds[0])
    np.random.set_state(seeds[1])
    torch.set_rng_state(seeds[2])
    torch.cuda.set_rng_state_all(seeds[3])


def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / (ss_tot + 1e-6))


class MetricStore:
    def __init__(self):
        self.metrics = {}

    def reset(self):
        self.metrics = {}

    def add_values(self, name: str, values: Union[torch.Tensor, np.ndarray, list]):
        if isinstance(values, torch.Tensor):
            values = values.cpu().float().numpy().flatten()
        if len(values) > bs and False:
            print(name, len(values))
        self.metrics.setdefault(name, []).extend(list(np.nan_to_num(values)))

    def regression(self, x, y):
        try:
            # Compute linear regression parameters (slope, intercept)
            slope, intercept = np.polyfit(self.metrics[x], self.metrics[y], 1)
            y_pred = slope * np.array(self.metrics[x]) + intercept
            r2 = r_squared(np.array(self.metrics[y]), y_pred)
            # x0, xf = (np.array(self.metrics[x]).min() - 0.1, np.array(self.metrics[x]).max() + 0.1)
            # y0, yf = (slope * x0 + intercept , slope * xf + intercept)
        except (np.linalg.LinAlgError, Exception) as err:
            print(err)
            y_pred, slope, intercept, r2 = np.array(self.metrics[y]) * 0, 0, 0, 0
        return y_pred, slope, intercept, r2


def patchwise_mse(input, target, patch_size=16):
    """
    input: (N, C, H, W, D)
    target: same shape
    """
    mse = torch.nn.MSELoss(reduction="mean")
    assert input.shape == target.shape
    N, C, H, W, D = input.shape
    mse_total = 0.0
    count = 0
    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            for k in range(0, D, patch_size):
                input_patch = input[
                    :, :, i : i + patch_size, j : j + patch_size, k : k + patch_size
                ]
                target_patch = target[
                    :, :, i : i + patch_size, j : j + patch_size, k : k + patch_size
                ]

                mse_total = mse_total + mse(input_patch, target_patch)
                count += 1

    return mse_total / count


def gaussian_kernel(
    window_size: Union[int, List[int]] = 11,
    sigma: float = 1.5,
    channels: int = 1,
):
    window_size = (
        window_size
        if not isinstance(window_size, int)
        else [window_size for _ in range(3)]
    )
    meshgrids = torch.meshgrid(
        [torch.arange(w, dtype=torch.float32) for w in window_size], indexing="ij"
    )
    kernel = 1
    for mgrid, w in zip(meshgrids, window_size):
        mean = (w - 1) / 2
        kernel *= torch.exp(
            -(((mgrid - mean) / sigma) ** 2) / 2
        )  # no normalization cause normalizing later
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, *kernel.size())
    kernel = kernel.repeat(channels, *[1] * (kernel.dim() - 1))
    return kernel


def eval_mse(model, inputs, labels):
    model.eval()
    segmentation_loss = 0
    reconstruction_loss = 0
    with torch.no_grad():
        patches = inputs
        reconstruction = model(patches, None, 0, 0)  # inference(model, inputs) # [0]
        reconstruction_loss = model.mse(reconstruction, patches)
    return reconstruction_loss


def compute_local_stats_(x, y, window_size=11, sigma=1.5, plot=False):
    # x, y: [B, C, H, W], assumed in range [0,1]
    channels = x.size(1)
    kernel = gaussian_kernel(window_size, sigma, channels).to(x.device)

    # Padding = window_size // 2 to keep size
    padding = window_size // 2

    # normalizes x and y
    if DATASET == "Brats":
        min_ = -3
        max_ = 3
    else:
        min_ = -1
        max_ = 3
    x = (x.clamp(min_, max_) - min_) / (max_ - min_)
    y = (y.clamp(min_, max_) - min_) / (max_ - min_)

    # Compute local means
    mu_x = F.conv3d(x, kernel, padding=padding, groups=channels)
    mu_y = F.conv3d(y, kernel, padding=padding, groups=channels)

    # Compute squares and product
    x_sq = x * x
    y_sq = y * y
    xy = x * y

    # Compute local means of squares and product
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv3d(x_sq, kernel, padding=padding, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv3d(y_sq, kernel, padding=padding, groups=channels) - mu_y_sq
    sigma_xy = F.conv3d(xy, kernel, padding=padding, groups=channels) - mu_xy

    # Clamp for numerical stability before sqrt
    sigma_x = torch.sqrt(torch.clamp(sigma_x_sq, min=1e-10))
    sigma_y = torch.sqrt(torch.clamp(sigma_y_sq, min=1e-10))

    C1 = 1e-4
    C2 = 9e-4
    C3 = C2 / 2
    lum = (2 * mu_x * mu_y + C1) / (mu_x_sq + mu_y_sq + C1)
    cont = (2 * sigma_x * sigma_y + C2) / (sigma_x_sq + sigma_y_sq + C2)
    struct = (sigma_xy + C3) / (sigma_x * sigma_y + C3)

    if plot and True:
        return lum, cont, struct
        neg_pos = (struct < 0).type(struct.type())
        pos = struct * (1 - neg_pos)
        neg = struct * neg_pos
        lum = (1 - lum) * mask
        cont = (1 - cont) * mask
        pos = (1 - pos) * mask
        neg = neg * mask
    else:
        return lum * cont * struct


def compute_local_stats(x, y, mask=1, window_size=11, sigma=1.5, plot=False):
    if plot:
        return compute_local_stats_(x, y, window_size, sigma, plot)

    reduce_axes = tuple(range(2, x.dim()))
    # normalizes x and y
    min_ = -1
    max_ = 1
    x = (x.clamp(min_, max_) - min_) / (max_ - min_)
    y = (y.clamp(min_, max_) - min_) / (max_ - min_)

    # Compute local means
    maskn = mask / mask.mean() if isinstance(mask, torch.Tensor) else mask
    mu_x = (x * maskn).mean(reduce_axes, keepdim=True)
    mu_y = (y * maskn).mean(reduce_axes, keepdim=True)
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    # Clamp for numerical stability before sqrt
    sigma_x_sq = (((x - mu_x) ** 2) * maskn).mean(reduce_axes, keepdim=True) + 1e-10
    sigma_y_sq = (((y - mu_y) ** 2) * maskn).mean(reduce_axes, keepdim=True) + 1e-10
    sigma_x = torch.sqrt(sigma_x_sq)
    sigma_y = torch.sqrt(sigma_y_sq)
    sigma_xy = (x * y * maskn).mean(reduce_axes, keepdim=True) - mu_xy

    C1 = 1e-4
    C2 = 9e-4
    C3 = C2 / 2
    lum = (2 * mu_x * mu_y + C1) / (mu_x_sq + mu_y_sq + C1)
    cont = (2 * sigma_x * sigma_y + C2) / (sigma_x_sq + sigma_y_sq + C2)
    struct = (sigma_xy + C3) / (sigma_x * sigma_y + C3)

    return (
        lum.mean(1, keepdim=True),
        cont.mean(1, keepdim=True),
        struct.mean(1, keepdim=True),
    )
