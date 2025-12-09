import copy
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.checkpoint import checkpoint

from cfg import *
from utils import gaussian_kernel

K = 5


def compute_image_gradients(image, mask):
    coarse = F.avg_pool3d(image * mask, kernel_size=K, stride=(1, 1, 1), padding=K // 2)
    count = F.avg_pool3d(mask, kernel_size=K, stride=(1, 1, 1), padding=K // 2)
    coarse = coarse / (count + 1e-6)

    grad = (image - coarse) * mask

    return grad


def compute_image_from_gradients(image, grad, mask):
    coarse = F.avg_pool3d(image * mask, kernel_size=K, stride=(1, 1, 1), padding=K // 2)
    count = F.avg_pool3d(mask, kernel_size=K, stride=(1, 1, 1), padding=K // 2)
    coarse = coarse / (count + 1e-6)

    image = coarse + grad
    image = image * mask + 1 - mask

    return image


class InstanceNorm3dPy(nn.Module):
    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        if self.track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))
        else:
            self.register_parameter("running_mean", None)
            self.register_parameter("running_var", None)

    def forward(self, x):
        N, C = x.shape[:2]
        # Flatten D x H x W
        x_reshaped = x.view(N, C, -1)

        if self.training or not self.track_running_stats:
            # Per-instance, per-channel stats
            mean = x_reshaped.mean(-1).view(N, C, 1, 1, 1)
            var = x_reshaped.var(-1, unbiased=False).view(N, C, 1, 1, 1)

            if self.track_running_stats:
                # Update running stats using batch-mean of instance stats
                with torch.no_grad():
                    batch_mean = mean.mean(dim=0).view(-1)
                    batch_var = var.mean(dim=0).view(-1)
                    self.running_mean.mul_(1 - self.momentum).add_(
                        self.momentum * batch_mean
                    )
                    self.running_var.mul_(1 - self.momentum).add_(
                        self.momentum * batch_var
                    )
        else:
            # Eval mode: use saved stats
            mean = self.running_mean.view(1, C, 1, 1, 1)
            var = self.running_var.view(1, C, 1, 1, 1)

        # Normalize
        x_hat = (x - mean) / (var + self.eps).sqrt()

        if self.affine:
            weight = self.weight.view(1, C, 1, 1, 1)
            bias = self.bias.view(1, C, 1, 1, 1)
            x_hat = x_hat * weight + bias

        return x_hat


TRACK_RUNNING_STATS = False
if TRACK_RUNNING_STATS:
    old_forward = nn.InstanceNorm3d.forward
    old_init = nn.InstanceNorm3d.__init__

    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        old_init(self, num_features, affine=affine)
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if self.track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))
        else:
            self.register_parameter("running_mean", None)
            self.register_parameter("running_var", None)

    def forward(self, x):
        if self.track_running_stats:
            if self.training:
                # Update running stats using batch-mean of instance stats
                with torch.no_grad():
                    N, C = x.shape[:2]
                    # Flatten D x H x W
                    x_reshaped = x.view(N, C, -1)
                    mean = x_reshaped.mean(-1).view(N, C, 1, 1, 1)
                    var = x_reshaped.var(-1, unbiased=False).view(N, C, 1, 1, 1)
                    batch_mean = mean.mean(dim=0).view(-1)
                    batch_var = var.mean(dim=0).view(-1)
                    self.running_mean.mul_(1 - self.momentum).add_(
                        self.momentum * batch_mean
                    )
                    self.running_var.mul_(1 - self.momentum).add_(
                        self.momentum * batch_var
                    )
            else:
                # Eval mode: use saved stats
                mean = self.running_mean.view(1, C, 1, 1, 1)
                var = self.running_var.view(1, C, 1, 1, 1)
                # Normalize
                x_hat = (x - mean) / (var + self.eps).sqrt()
                if self.affine:
                    weight = self.weight.view(1, C, 1, 1, 1)
                    bias = self.bias.view(1, C, 1, 1, 1)
                    x_hat = x_hat * weight + bias
                return x_hat

        return old_forward(self, x)

    # Patch the class
    nn.InstanceNorm3d.__init__ = __init__
    nn.InstanceNorm3d.forward = forward


class Soft_dice(nn.Module):
    def __init__(self, include_background=True):
        super(Soft_dice, self).__init__()
        self.include_background = include_background

    @torch.no_grad()
    def non_zero_map(self, x):
        out = (x > -1).any(1).unsqueeze(1).type(x.type())
        reduce_axes = tuple(range(1, out.dim()))
        # out /= out.mean() if self.training else out.mean(dim=reduce_axes, keepdim=True)
        return out

    def forward(
        self,
        inputs: torch.Tensor,
        probabilities: torch.Tensor,
        labels: torch.Tensor,
        merge_classes: bool = False,
    ):
        slicing = slice(0, None) if self.include_background else slice(1, None)

        mask = self.non_zero_map(inputs)

        reduce_axes = (
            tuple(range(1, probabilities.dim()))
            if merge_classes
            else tuple(range(2, probabilities.dim()))
        )  # sum through volume but not batch and class

        num = torch.sum((probabilities * labels * mask)[:, slicing], dim=reduce_axes)
        denom = torch.sum((probabilities**2 * mask)[:, slicing], dim=reduce_axes)
        denom = denom + (labels**2 * mask)[:, slicing].sum(dim=reduce_axes)
        dice = 2 * num / (denom + 1e-6)

        return dice


class MSELoss(nn.Module):
    def __init__(self):
        super(MSELoss, self).__init__()
        self.mse = torch.nn.MSELoss(reduction="none")
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2)
        self.bias = 0.5 * float(np.log(2 * np.pi))

    def forward(
        self,
        inputs,
        ground_truth,
        labels,
        reduction="mean",
        rescale=False,
        evaluating=False,
    ):
        non_zero_map = (ground_truth > -1).type(inputs.type())
        outputs = F.mse_loss(
            inputs * non_zero_map, ground_truth * non_zero_map, reduction=reduction
        )  # self.pool(

        if reduction == "none":
            inputs.data.mul_(non_zero_map).add_(non_zero_map - 1)
            scale_map = 1
        else:
            scale_map = (1 / non_zero_map.mean()).detach()

        outputs = outputs if not evaluating else [outputs, outputs]
        if reduction == "mean":
            if self.training and False:
                outputs = (
                    outputs.sum() / non_zero_map.sum()
                    if not evaluating
                    else [out.sum() / non_zero_map.sum() for out in outputs]
                )
            else:
                outputs = (
                    outputs * scale_map
                    if not evaluating
                    else [out * scale_map for out in outputs]
                )
            return outputs
        elif reduction == "none":
            return outputs
        else:
            raise NotImplementedError("Reduction must be mean or none")


class SegmentationLoss(nn.Module):
    def __init__(self, mode="mse"):
        super(SegmentationLoss, self).__init__()
        self.mode = mode
        self.weights = torch.from_numpy(np.array(class_weights))  # .view(1,-1,1,1,1)
        self.weights = self.weights * len(self.weights) / self.weights.sum()
        self.weights.require_grad = False

    def forward(self, *args, **kwargs):
        output = self.forward_dice(*args, **kwargs)
        if kwargs.get("training", True):
            return torch.mean(output * self.weights.cuda())
        else:
            return output

    @torch.no_grad()
    def non_zero_map(self, x, norm=True):
        out = (x > -1).all(1).unsqueeze(1).type(x.type())
        if norm:
            out /= (
                out.mean()
                if self.training
                else out.mean(dim=tuple(range(1, out.dim())), keepdim=True)
            )
        return out

    @torch.autocast(DEVICE, enabled=False)
    def forward_dice(self, inputs, predictions, labels, training=False):
        if (
            predictions.min() < 0
            or predictions.max() > 1
            or labels.min() < 0
            or labels.max() > 1
        ):
            print(predictions.min(), predictions.max(), labels.min(), labels.max())
        reduce_axes = tuple(range(2, inputs.dim()))
        reduce_axes = (
            reduce_axes if not training else [0, *reduce_axes]
        )  # batch dice at training, sample dice at eval
        non_zero = self.non_zero_map(inputs, norm=False)
        labels = labels.type(predictions.type())
        num = torch.sum(predictions * labels * non_zero, dim=reduce_axes)
        denom = torch.sum((predictions**2) * non_zero, dim=reduce_axes) + torch.sum(
            labels * non_zero, dim=reduce_axes
        )
        dice = (2 * num) / (denom + 1)
        dice = (
            1 - dice if DATASET in ("Brats") else 1 - dice[..., 1:]
        )  # exclude background when multiclass (learned indirectly through other classes), include it when 1 class for training stability
        if training:
            if dice.min() < 0:
                print(
                    f"Dice should be positive, there's a bug somewhere (: \n {num, denom, torch.sum((predictions**2) * non_zero, dim=reduce_axes), torch.sum(labels * non_zero, dim=reduce_axes), dice}"
                )
            if dice.mean() > 1:
                print(num, denom, dice)
        return dice


class Lambda_layer(nn.Module):
    def __init__(self, lambda_):
        super(Lambda_layer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        out = self.lambda_(x)
        return out


class ResidualBlock3D(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        dropout_prob: Union[float, int] = 0,
        up_: bool = False,
        skip: bool = True,
        instance: bool = instance,
        track_running_stats: bool = False,
        CHECKPOINT: bool = False,
        squeeze_factor: int = 4,
        min_features: int = 16,
        zero_init: bool = False,
        dropout: float = 0.0,
        mode: str = "seg",
    ):
        super().__init__()

        in_ch = int(in_ch)

        out_ch = int(out_ch)
        conv_class = nn.ConvTranspose3d if up_ else nn.Conv3d
        self.up = up_
        # Convolutions
        self.conv1 = conv_class(in_ch, out_ch, 3, padding=1, bias=False)
        self.conv2 = conv_class(out_ch, out_ch, 3, padding=1, bias=False)
        # Norm
        if instance:  # up_ and not recon:
            self.bn1 = nn.InstanceNorm3d(
                out_ch, affine=True, track_running_stats=track_running_stats
            )
            self.bn2 = nn.InstanceNorm3d(
                out_ch, affine=True, track_running_stats=track_running_stats
            )
        else:
            self.bn1 = nn.BatchNorm3d(in_ch)
            self.bn2 = nn.BatchNorm3d(out_ch)

        if skip:
            torch.nn.init.constant_(self.bn2.weight, 0)

        self.checkpoint = (
            CHECKPOINT and not up_
        )  # up layers don't have dropout -> checkpoint whole block instead

        # Activation
        self.relu = nn.SiLU()
        # Dropout (not active yet)
        self.drop = (
            nn.Identity()
            if dropout_prob <= 0 and skip and not up_
            else nn.Dropout3d(dropout_prob)
        )
        if dropout > 0.0:
            self.drop = nn.Dropout3d(dropout)

        if not skip:
            self.skip = None
        else:
            if in_ch < out_ch:
                self.skip_block = nn.Sequential(
                    conv_class(in_ch, out_ch - in_ch, 1, bias=False),
                    nn.InstanceNorm3d(out_ch - in_ch, affine=True)
                    if instance
                    else nn.BatchNorm3d(out_ch - in_ch),
                )
                self.skip = lambda x: torch.cat([self.skip_block(x), x], dim=1)
            elif in_ch > out_ch and up_:  # checking up_ just to be sure
                self.skip = Lambda_layer(lambda x: x[:, -out_ch:])  #
                if mode == "recon":
                    self.skip = nn.Sequential(
                        conv_class(in_ch, out_ch, 1, bias=False),
                        nn.InstanceNorm3d(out_ch, affine=True)
                        if instance
                        else nn.BatchNorm3d(out_ch),
                    )
            else:
                self.skip = nn.Identity()

    def forward(self, x):
        residual = 0
        if self.skip is not None:  # don't use residual blocks for up path
            residual = self.skip(x)

        if self.checkpoint:
            out = checkpoint(self.conv1, x, use_reentrant=False)
        else:
            out = self.conv1(x)
        out = self.relu(self.bn1(out))
        out = self.drop(out)
        if self.checkpoint:
            out = checkpoint(self.conv2, out, use_reentrant=False)
        else:
            out = self.conv2(out)
        out = self.bn2(out)

        return self.relu(out + residual)


class UpsampleResidualConv(nn.Module):
    """
    implements a conv with a residual connection
    batchNorm layer is initialized to 0 to have identity function at training start
    """

    def __init__(self, in_, out_, *args, **kwargs):
        super().__init__()

        in_, out_ = [int(in_), int(out_)]
        self.CHECKPOINT = kwargs.pop("CHECKPOINT", True)
        bias = kwargs.pop("bias", False)
        depth = kwargs.pop("depth", True)
        self.conv = nn.Conv3d(in_, out_, *args, bias=bias, **kwargs)
        self.scale_factor = 2 if depth else (2, 2, 1)

    def forward_(self, x):
        out = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
        out = self.conv(out)
        return out

    def forward(self, x):
        if self.CHECKPOINT:
            return checkpoint(self.forward_, x, use_reentrant=False)
        else:
            return self.forward_(x)


"""
Unet with residual blocks
"""


class LiteSegResNet3D(nn.Module):
    def __init__(
        self,
        *args,
        cfg: DictConfig = None,
        max_filters: int = 128,
        recon: bool = True,
        skip_mode: str = "add",
        res_dropout_prob: float = 0,
        blocks_down: int = 1,
        blocks_up: int = 1,
        out_channels: int = 1,
        in_channels: int = 1,
        init_filters: int = 32,
        dropout_prob: float = 0.0,
        main: bool = True,
        class_: bool = False,
        **kwargs,
    ):
        super().__init__()

        for key, val in cfg.model.items():
            if key in [*kwargs.keys()]:
                kwargs[key] = val

        self.cfg = cfg
        self.recon = cfg.model.recon
        self.skip_mode = cfg.model.skip_mode
        self.max_filters = cfg.model.max_filters
        self.dropout_prob = cfg.model.dropout_prob
        self.res_dropout_prob = cfg.model.res_dropout_prob
        self.res_dropout_prob_recon = cfg.model.res_dropout_prob_recon

        output_classes = 1 if cfg.dataset in ("Brats", "LUNG") else 3
        output_classes = 6 if cfg.dataset == "ABDO1k" else output_classes
        self.output_classes = output_classes
        self.multiclass = output_classes > 1

        self.blocks_down = cfg.model.blocks_down
        self.blocks_up = cfg.model.blocks_up
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.init_filters = cfg.model.init_filters

        self.instance = cfg.model.instance
        self.skip_mode = cfg.model.skip_mode
        self.detach_recon = cfg.model.detach_recon
        self.CHECKPOINT = cfg.CHECKPOINT
        self.NNUNET = False

        self.main = main
        self.class_ = class_
        self._make_layers()

        self.recon_only = False
        self.seg_only = False
        self.output_logits = False
        self.slide = False

    def _make_layers(self):
        self.down_layers = self._make_down_layers()
        self.up_layers, self.up_samples = self._make_up_layers()

        if self.recon and self.main:
            self.blocks_up = [1] * len(self.blocks_up)
            if self.main and False:
                cfg = copy.deepcopy(self.cfg)
                cfg.model.blocks_down = [1, 1, 1, 1]
                cfg.model.blocks_up = [1, 1, 1, 1]
                cfg.model.init_filters = self.init_filters // 2
                cfg.model.max_filters = self.init_filters * 2
                cfg.model.dropout_prob = 0.0
                cfg.model.res_dropout_prob = 0.0
                cfg.model.res_dropout_prob_recon = 0.0
                cfg.model.detach_recon = False
                model_args_bis = {**model_args}
                self.unet_bis = LiteSegResNet3D(cfg=cfg, **model_args_bis, main=False)
                self.unet_bis.conv_final = nn.Identity()
                self.unet_bis.conv_final_bis = nn.Identity()
                self.unet_bis.convInit = nn.Identity()
                self.unet_bis.output_logits = True
                # self.unet_bis.up_layers_bis, self.unet_bis.up_sample_bis = self.unet_bis.up_layers, self.unet_bis.up_samples
                # self.unet_bis.up_layers, self.unet_bis.up_samples = None, None
                self.up_layers_bis, self.up_sample_bis = None, None
                self.unet_bis.down_layers[0] = nn.Identity()
                replace_instance_norm_by_batchnorm(self.unet_bis)
                self.conv_final_bis = self._make_final_conv(
                    self.in_channels,
                    self.init_filters // 4,
                    seg=False,
                    track_running_stats=TRACK_RUNNING_STATS,
                )
            else:
                self.up_layers_bis, self.up_sample_bis = self._make_up_layers(
                    squeeze_factor=4,
                    track_running_stats=TRACK_RUNNING_STATS,
                    dropout=self.res_dropout_prob_recon,
                    mode="recon",
                )
                if self.class_:
                    self.conv_final_bis = nn.Sequential(
                        Lambda_layer(
                            lambda x: F.max_pool3d(x, kernel_size=p_size).reshape(
                                x.shape[:2]
                            )
                        ),
                        nn.Dropout(0.2),
                        nn.Linear(
                            min(
                                self.init_filters * 2 ** (len(self.blocks_up) - 1),
                                self.max_filters,
                            ),
                            self.init_filters,
                        ),
                        nn.SiLU(),
                        nn.Linear(self.init_filters, self.output_classes),
                    )
                else:
                    self.conv_final_bis = self._make_final_conv(
                        self.in_channels,
                        seg=False,
                        track_running_stats=TRACK_RUNNING_STATS,
                    )

            self.projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.InstanceNorm3d(self.init_filters // 2, affine=True)
                        if self.instance
                        else nn.BatchNorm3d(self.init_filters // 2),
                        nn.Conv3d(
                            min(
                                self.init_filters * 2 ** (len(self.blocks_up) - i - 1),
                                self.max_filters,
                            ),
                            self.init_filters,
                            1,
                            bias=False,
                        ),
                    )
                    for i in range(len(self.blocks_up))
                ]
            )[:-1]
            [projs[1].weight.data.mul_(1 / len(self.projs)) for projs in self.projs]

        self.convInit = nn.Sequential(
            nn.Conv3d(
                self.in_channels,
                self.init_filters // 2,
                5,
                bias=False,
                padding=2,
                stride=1,
            ),
            nn.InstanceNorm3d(self.init_filters // 2, affine=True)
            if self.instance
            else nn.BatchNorm3d(self.init_filters // 2),
            nn.SiLU(),
            ResidualBlock3D(
                self.init_filters // 2,
                self.init_filters,
                self.res_dropout_prob,
                skip=True,
                instance=self.instance,
                CHECKPOINT=self.CHECKPOINT,
            ),
        )

        self.conv_final = self._make_final_conv(self.out_channels, seg=True)

        self.dice_loss = SegmentationLoss(mode="dice")
        self.dice_metric = Soft_dice()
        self.sig = nn.Sigmoid()
        self.mse = MSELoss()

    def train(self, to_train: bool = True):
        super().train(to_train)
        if (self.recon and self.cfg.recon_only) and to_train:
            for name, module in self.named_modules():
                name = name.lower()
                branch = (
                    "recon"
                    if ("_bis" in name) or ("reconstruction_branch" in name)
                    else "seg"
                )
                if "seg" in branch:
                    module.eval()  # ensure no running_stats tracking in Norm layers
            self.training = True
        return self

    def activate_dropout(self, train=True, branch=None):
        for name, layer in self.named_modules():
            if isinstance(layer, nn.Dropout3d):
                if branch is not None:
                    this_branch = (
                        "recon"
                        if ("_bis" in name) or ("reconstruction_branch" in name)
                        else "seg"
                    )
                    this_branch = "vq" if ("vq" in name) else this_branch
                    this_branch = "latent" if ("latent" in name) else this_branch
                    if this_branch in branch:
                        layer = layer.train(train)
                else:
                    layer = layer.train(train)

    def _make_down_layers(self):
        down_layers = nn.ModuleList()
        blocks_down, filters = (self.blocks_down, self.init_filters)
        for i, item in enumerate(blocks_down):
            layer_in_channels = int(min(filters * 2 ** max(0, i - 1), self.max_filters))
            layer_out_channels = min(filters * 2**i, self.max_filters)
            # print(i, layer_in_channels, layer_out_channels)
            if self.main:
                down_layer = nn.Sequential(
                    nn.Identity() if i == 0 else nn.MaxPool3d(kernel_size=2, stride=2),
                    *[
                        ResidualBlock3D(
                            layer_in_channels if _ == 0 else layer_out_channels,
                            layer_out_channels,
                            self.res_dropout_prob,
                            skip=True,
                        )
                        for _ in range(item)
                    ],
                )
                down_layers.append(down_layer)
            else:
                print(
                    i,
                    layer_in_channels,
                    layer_out_channels,
                    max(1, layer_out_channels // layer_in_channels),
                )
                repeat_ = max(1, layer_out_channels // layer_in_channels)
                down_layer = nn.Sequential(
                    nn.Identity() if i == 0 else nn.MaxPool3d(kernel_size=2, stride=2),
                    Lambda_layer(
                        lambda xxx: torch.concat([xxx for _ in range(repeat_)], dim=1)
                    )
                    if repeat_ > 1
                    else nn.Identity(),
                )
                down_layers.append(down_layer)
        return down_layers

    def _make_up_layers(
        self, squeeze_factor=1, track_running_stats=False, dropout=0.0, mode="seg"
    ):
        up_layers, up_samples = nn.ModuleList(), nn.ModuleList()
        blocks_up, filters = (
            self.blocks_up,
            self.init_filters,
        )
        n_up = len(blocks_up)
        if mode == "recon":
            self.latent_dropouts_bis = nn.ModuleList(
                [nn.Dropout3d(self.dropout_prob) for i in enumerate(blocks_up)]
            )
        for i, block_up in enumerate(blocks_up):
            sample_in_channels_ = min(filters * 2 ** (n_up - i - 1), self.max_filters)
            sample_in_channels = sample_in_channels_
            if i > 0:
                sample_in_channels = max(
                    sample_in_channels_ // squeeze_factor, filters // 2
                )
            sample_out_channels = max(
                min(filters * 2 ** (n_up - i - 2), self.max_filters) // squeeze_factor,
                filters // 2,
            )
            sample_between_channels = max(
                sample_in_channels // squeeze_factor, filters // 2
            )
            in_channels = min(filters * 2 ** (n_up - i - 1), self.max_filters)
            out_channels = min(filters * 2 ** (n_up - i - 2), self.max_filters)
            if mode == "seg":  # or True:
                out_channels = max(out_channels, filters)
            else:
                out_channels = max(out_channels, filters // 2)
            if mode == "seg":
                # print(i, out_channels, sample_between_channels, sample_in_channels_)
                up_layers.append(
                    nn.Sequential(
                        *[
                            ResidualBlock3D(
                                out_channels + sample_between_channels
                                if _ == 0
                                else sample_out_channels,
                                sample_out_channels,
                                0.0,
                                up_=True,
                                skip=True,
                                squeeze_factor=squeeze_factor,
                                track_running_stats=track_running_stats,
                            )
                            for _ in range(block_up)
                        ]
                    )
                )
            elif self.class_:
                nn.Sequential(
                    *[
                        ResidualBlock3D(
                            out_channels + sample_out_channels
                            if _ == 0
                            else sample_in_channels,
                            sample_in_channels,
                            dropout,
                            skip=True,
                        )
                        for _ in range(block_up)
                    ],
                )
            elif False:  # True
                # print(i, out_channels, sample_between_channels, sample_in_channels_)
                up_layers.append(
                    nn.Sequential(
                        # self.latent_dropouts_bis[i],
                        *[  # max(out_channels, filters) + sample_between_channels + sample_in_channels_
                            ResidualBlock3D(
                                out_channels + sample_between_channels
                                if _ == 0
                                else sample_out_channels,  # [sample_out_channels] *2 if _>0 else [sample_between_channels, out_channels],
                                sample_out_channels,
                                0.0,
                                up_=True,
                                skip=True,
                                dropout=dropout,
                                mode=mode,
                                squeeze_factor=squeeze_factor,
                                track_running_stats=track_running_stats,
                            )
                            for _ in range(block_up)
                        ]
                    )
                )
            else:
                # print(i, out_channels, sample_between_channels, sample_in_channels_)
                up_layers.append(
                    nn.Sequential(
                        self.latent_dropouts_bis[i],
                        nn.Sequential(
                            nn.Conv3d(
                                int(out_channels + sample_between_channels),
                                int(sample_out_channels),
                                1,
                                padding=0,
                                bias=False,
                            ),
                            nn.InstanceNorm3d(
                                sample_out_channels,
                                affine=True,
                                track_running_stats=track_running_stats,
                            )
                            if self.instance
                            else nn.BatchNorm3d(sample_out_channels),
                            nn.SiLU(),
                        ),
                        *[  # max(out_channels, filters) + sample_between_channels + sample_in_channels_
                            ResidualBlock3D(
                                sample_out_channels,  # [sample_out_channels] *2 if _>0 else [sample_between_channels, out_channels],
                                sample_out_channels,
                                dropout,
                                up_=True,
                                skip=True,
                                dropout=dropout,
                                mode=mode,
                                squeeze_factor=squeeze_factor,
                                track_running_stats=track_running_stats,
                            )
                            for _ in range(block_up)
                        ],
                    )
                )
            if self.class_ and mode == "recon":
                up_samples.append(
                    nn.Identity() if i == 0 else nn.MaxPool3d(kernel_size=2, stride=2)
                )
            else:
                up_samples.append(
                    UpsampleResidualConv(
                        sample_in_channels,
                        sample_between_channels,
                        3,
                        padding=1,
                        bias=False,
                    )
                )
        up_samples[-1] = nn.Sequential(
            nn.Conv3d(
                sample_in_channels, sample_between_channels, 1, padding=0, bias=False
            ),
            nn.InstanceNorm3d(
                sample_between_channels,
                affine=True,
                track_running_stats=track_running_stats,
            )
            if self.instance
            else nn.BatchNorm3d(sample_between_channels),
        )

        if self.class_ and mode == "recon":
            up_layers = self._make_down_layers()
            up_samples[-1] = nn.MaxPool3d(kernel_size=2, stride=2)  # nn.Identity()
            # up_samples = up_samples[::-1]
        return up_layers, up_samples

    def _make_final_conv(
        self,
        out_channels: int,
        in_channels: int = 0,
        seg=True,
    ):
        layer = nn.Conv3d(
            self.init_filters // 2
            if in_channels is None
            else int(in_channels),  # if seg else 4*(self.init_filters//2),
            out_channels,  # if seg else out_channels*3,
            kernel_size=3,
            padding=1,
            bias=True,  # seg or not self.instance,
        )
        if layer.bias is not None:
            if self.multiclass and seg:
                torch.nn.init.constant_(
                    layer.bias, -5
                )  # smooth the predictions towards random at the beginning of the training when using softmax
            else:
                torch.nn.init.constant_(layer.bias, 0)
                if not seg:
                    torch.nn.init.constant_(layer.weight, 0)
        if not seg:  # add hardtanh to reconstruction branch to keep predictions within possiblie range of values
            min_, max_ = (-0.99, 1)
            self.hardt = nn.Hardtanh(min_val=min_, max_val=max_, inplace=False)
            return nn.Sequential(
                layer,  # nn.Identity() if not self.instance else nn.InstanceNorm3d(out_channels, affine=False, track_running_stats=track_running_stats),
            )
        else:
            return nn.Sequential(
                layer,  # nn.Hardtanh(min_val=0, max_val=1, inplace=False),
            )

    def encode(
        self, x: torch.Tensor, lab: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        #
        x = self.convInit(x)

        down_x = []
        loss = 0
        for level, down in enumerate(self.down_layers):
            down_x.append(x)
            x = down(x)  # + skip(x)

        return x, down_x, loss

    def decode(
        self,
        x: torch.Tensor,
        up_sample: Optional[list[torch.Tensor]],
        up_x: Optional[list[torch.Tensor]],
        down_x: list[torch.Tensor],
        conv_final: torch.nn.Module,
        labels: Optional[list[torch.Tensor]] = None,
        inputs: Optional[torch.Tensor] = None,
        mode: str = "seg",
    ) -> torch.Tensor:
        output_list = []
        vq_loss = 0
        if self.class_ and mode == "recon":
            down_x = down_x[:-1][::-1]

        if mode == "recon" and up_sample is None:
            x, down_x, _ = self.unet_bis.encode(down_x[-1].detach(), labels)
            down_x.reverse()
            x, loss, down_x = self.unet_bis.decode(
                x,
                self.unet_bis.up_samples,
                self.unet_bis.up_layers,
                down_x,
                self.conv_final_bis,
                labels,
                inputs,
            )
            output_list.append(x)
        elif mode == "recon" and False:
            # up_x(down_x[-1])
            down_xi = down_x[-1]
            if self.CHECKPOINT:
                x = checkpoint(up_x[-1], down_xi, use_reentrant=False)
            else:
                x = up_x[-1](down_xi)
            output_list = [x, None]
            x = conv_final(x)
        else:
            for i, (up, upl) in enumerate(zip(up_sample, up_x)):
                if not self.NNUNET and not (self.class_ and mode == "recon"):
                    x = up(x)
                down_xi = down_x[i]
                # print(i, x.shape, down_xi.shape)

                if (mode == "recon" or mode == "vq") and False:  #
                    down_xi, vq = self.vq_layers[i](down_xi)
                    vq_loss = vq_loss + vq

                if self.skip_mode == "add":
                    x = x + down_xi
                elif self.skip_mode == "concat":
                    x = torch.cat((x, down_xi), dim=1)

                if self.class_ and mode == "recon":  # and False:
                    x = up(x)

                if mode == "seg" and False:
                    down_x[i] = x

                if self.CHECKPOINT:
                    x = checkpoint(upl, x, use_reentrant=False)
                else:
                    x = upl(x)

                if mode == "seg":  # and False:
                    down_x[i] = x

                if self.NNUNET:  # and not (self.class_ and mode=="recon"):
                    x = up(x)
                output_list.append(x)

            output = 0
            # output_list = output_list[:-1]
            if mode == "recon" and False:
                output_list = [proj(o) for o, proj in zip(output_list, self.projs)]
                count = 0
                output = output_list[0]
                for o in output_list[1:]:
                    output = F.interpolate(output, scale_factor=2, mode="nearest") + o
                    count += 1
            x = conv_final(x + output)

        return x, vq_loss, down_x, output_list[-2]  # output

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        segmentation_loss: Optional[torch.Tensor] = None,
        reconstruction_loss: Optional[torch.Tensor] = None,
        vq_loss: Optional[torch.Tensor] = None,
        mode: str = "seg",
        noise: bool = False,
        norm: tuple = (0, 1),
    ) -> torch.Tensor:
        mixed = (AMP and self.training) or (VAL_AMP and not self.training)
        with torch.autocast(DEVICE, enabled=mixed):
            if (
                x.shape[1] < self.in_channels
            ):  # inference on ct with a model trained on brats
                x = x.repeat(1, 4, 1, 1, 1)

            inputs = x.clone()
            mask = (inputs > -1).type(x.type())

            if np.random.rand() < 0.75 and self.training and noise and False:
                sigma = np.random.rand() * 0.9 + 0.1
                kernel = gaussian_kernel(11, sigma, 1).to(device)
                x = F.conv3d(x, kernel, padding=5, groups=1)

            if self.instance:
                if norm is None:
                    reduce_ax = tuple(range(2, x.dim()))
                    maskn = mask / mask.mean(dim=reduce_ax, keepdim=True)
                    mean = torch.mean(x * maskn, dim=reduce_ax, keepdim=True).detach()
                    std = (x - mean) ** 2
                    std = torch.mean(std * maskn, dim=reduce_ax, keepdim=True).detach()
                    std = torch.sqrt(std + 1e-6).detach()
                    x = (x - mean) / std
                    x = x * mask
                    # x = x.detach()
                else:
                    mean, std, mask = norm
                    x = (x - mean) / std
                    x = x * mask

            with torch.set_grad_enabled(self.training):
                if (
                    inputs.shape[1] > self.in_channels
                ):  # inference on brats with a model trained on ct
                    xi = []
                    down_xi = []
                    for __i in range(4):
                        outs = self.encode(x[:, __i].unsqueeze(1), labels)
                        xi.append(outs[0])
                        outs[1].reverse()
                        down_xi.append(outs[1])
                        del outs
                    x = xi
                    down_x = down_xi
                    del xi, down_xi
                else:
                    x, down_x, _ = self.encode(x, labels)
                    down_x.reverse()
                    # x = self.drop(x)

        if self.training:
            return self.train_forward(
                inputs,
                mean,
                std,
                x,
                labels,
                down_x,
                mask,
                segmentation_loss,
                reconstruction_loss,
                vq_loss,
                mode,
            )
        return self.val_forward(inputs, mean, std, x, down_x, mask, mode)

    @torch.autocast(DEVICE, enabled=AMP)
    def train_forward(
        self,
        inputs: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        x: torch.Tensor,
        labels: torch.Tensor,
        down_x: List[torch.Tensor],
        mask: torch.Tensor = None,
        segmentation_loss: torch.Tensor = None,
        reconstruction_loss: torch.Tensor = None,
        vq_loss: torch.Tensor = None,
        mode: str = "seg",
    ) -> torch.Tensor:
        x_bis_ = None
        out, loss, down_x, out2 = self.decode(
            x, self.up_samples, self.up_layers, down_x, self.conv_final, labels, inputs
        )
        loss = 0  # torch.stack(loss, dim=0).mean()
        out = out[:, -labels.size(1) :]
        if self.multiclass:
            out = F.softmax(out, dim=1)
            """
            out1, out2 = out[:,:1], out[:,1:]
            out1 = F.sigmoid(out1)
            out2 = F.softmax(out2, dim=1)
            out = torch.concat([1- out1, out1.detach()*out2], dim=1) # prob of bckg for bckg, prob of non-bckg*prob of class for rest
            del out1, out2
            """
        else:
            out = F.sigmoid(out)
            out = torch.cat([1 - out, out], dim=1)
        segmentation_loss += self.dice_loss(
            inputs, out, labels, True
        )  # self.dice(x, labels)

        x_bis_ = 0
        if self.recon:  #
            if self.detach_recon or True:  # and False: #
                x_bis_, loss, _, _ = self.decode(
                    x.clone().detach(),
                    self.up_sample_bis,
                    self.up_layers_bis,
                    [d.detach() for d in down_x],
                    self.conv_final_bis,
                    labels,
                    inputs,
                    mode="recon",
                )
            else:
                x_bis_, loss, _, _ = self.decode(
                    out2 if self.class_ else x,
                    self.up_sample_bis,
                    self.up_layers_bis,
                    down_x,
                    self.conv_final_bis,
                    labels,
                    inputs,
                    mode="recon",
                )

            try:
                loss = loss.mean()
            except Exception:
                pass

            if self.instance:
                if True:
                    x_bis_ = x_bis_ * mask
                    x_bis_ = x_bis_ * std + mean
                else:
                    if True:
                        reduce_ax = tuple(range(2, x_bis_.dim()))
                        maskn = mask / mask.mean(dim=reduce_ax, keepdim=True)
                        mean2 = torch.mean(
                            x_bis_ * maskn, dim=reduce_ax, keepdim=True
                        ).detach()
                        std2 = (x_bis_ - mean2) ** 2
                        std2 = torch.mean(
                            std2 * maskn, dim=reduce_ax, keepdim=True
                        ).detach()
                        std2 = torch.sqrt(std2 + 1e-6).detach()
                        x_bis_ = (x_bis_ - mean2) / std2
                        x_bis_ = x_bis_ * mask
                        x_bis_ = x_bis_ * std + mean
                    else:
                        x_bis_ = compute_image_from_gradients(inputs, x_bis_, mask)

            x_bis_ = self.hardt(x_bis_) * mask + mask - 1

        if self.recon:
            # reconstruction_loss += self.mse(x_bis_, inputs, labels)
            if self.recon_only:
                return reconstruction_loss  # + vq_loss

        del inputs, x, down_x, std, mean
        return segmentation_loss, reconstruction_loss, vq_loss + loss, x_bis_, out

    @torch.no_grad()
    @torch.autocast(DEVICE, enabled=VAL_AMP)
    def val_forward(
        self,
        inputs: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        X: Union[List[torch.Tensor], torch.Tensor],
        down_x: Union[List[torch.Tensor], List[List[torch.Tensor]]],
        mask: torch.Tensor = None,
        mode: str = "seg",
    ) -> torch.Tensor:
        x_bis_ = None
        if not self.recon_only:
            if isinstance(X, torch.Tensor) or True:
                x, vq, down_x, _ = self.decode(
                    X,
                    self.up_samples,
                    self.up_layers,
                    down_x,
                    self.conv_final,
                    mode=mode,
                )
            else:
                X = 0
                for xi, down_xi in zip(X, down_x):
                    xi, vq, down_xi, _ = self.decode(
                        xi,
                        self.up_samples,
                        self.up_layers,
                        down_xi,
                        self.conv_final,
                        mode=mode,
                    )
                    X += xi
                    del xi
                x = X / 4

            self.vq = None
            # cross-dataset inferences
            if not self.cfg.model_eval == "None":
                if x.shape[1] > self.output_classes:
                    x = x[:, -self.output_classes :]
                elif x.shape[1] < self.output_classes:
                    new_x = (
                        torch.empty(
                            x.shape[0],
                            self.output_classes - x.shape[1],
                            x.shape[-3],
                            x.shape[-2],
                            x.shape[-1],
                        )
                        .fill_(-1e6)
                        .to(x.device)
                    )
                    x = torch.concat((new_x, x), dim=1)
                    del new_x

            if self.multiclass:
                x = F.softmax(x, dim=1) * mask
                """
                out1, out2 = x[:,:1], x[:,1:]
                out1 = F.sigmoid(out1)
                out2 = F.softmax(out2, dim=1)
                out = torch.concat([1 -out1, out1*out2], dim=1)
                del out1, out2
                """
            else:
                x = F.sigmoid(x)
                x = torch.nan_to_num(x)
                x = torch.cat([1 - x, x], dim=1) * (mask == 1).all(1).unsqueeze(1).type(
                    x.type()
                )
        else:
            if isinstance(X, torch.Tensor) or True:
                _, _, down_x, _ = self.decode(
                    X.clone(), self.up_samples, self.up_layers, down_x, self.conv_final
                )
            else:
                x_bis_ = []
                for xi, down_x_i in zip(X, down_x):
                    _, _, down_x_i2, _ = self.decode(
                        xi.clone(),
                        self.up_samples,
                        self.up_layers,
                        down_x_i,
                        self.conv_final,
                    )
                    down_x_i.copy_(down_x_i2)

        if self.recon and not self.seg_only:
            if isinstance(X, torch.Tensor) or True:
                x_bis_, _, _, _ = self.decode(
                    X,
                    self.up_sample_bis,
                    self.up_layers_bis,
                    down_x,
                    self.conv_final_bis,
                    mode="recon",
                )
            else:
                x_bis_ = []
                for xi, down_x_i in zip(X, down_x):
                    x_bis_i, _, _, _ = self.decode(
                        xi,
                        self.up_sample_bis,
                        self.up_layers_bis,
                        down_x_i,
                        self.conv_final_bis,
                        mode="recon",
                    )
                    x_bis_.append(x_bis_i)
                    del x_bis_i
                x_bis_ = torch.concat(x_bis_, dim=1)

                if (
                    x_bis_.shape[1] > std.shape[1]
                ):  # inference with brats model on CT data
                    x_bis_ = x_bis_.mean(1, keepdim=True)
                elif (
                    x_bis_.shape[1] < std.shape[1]
                ):  # inference with CT model on brats data
                    x_bis_ = x_bis_.repeat(1, 4, 1, 1, 1)

            if self.instance:
                if True:
                    x_bis_ = x_bis_ * mask
                    x_bis_ = x_bis_ * std + mean
                else:
                    if True:
                        reduce_ax = tuple(range(2, x_bis_.dim()))
                        maskn = mask / mask.mean(dim=reduce_ax, keepdim=True)
                        x_bis_ = self.hardt(x_bis_)
                        mean2 = torch.mean(
                            x_bis_ * maskn, dim=reduce_ax, keepdim=True
                        ).detach()
                        std2 = (x_bis_ - mean2) ** 2
                        std2 = torch.mean(
                            std2 * maskn, dim=reduce_ax, keepdim=True
                        ).detach()
                        std2 = torch.sqrt(std2 + 1e-6).detach()
                        x_bis_ = (x_bis_ - mean2) / std2
                        x_bis_ = x_bis_ * mask
                        x_bis_ = x_bis_ * std + mean
                    else:
                        x_bis_ = compute_image_from_gradients(inputs, x_bis_, mask)
            x_bis_ = self.hardt(x_bis_) * mask + mask - 1
            # x_bis_ = torch.stack((x_bis_[:, 0] + x_bis_[:, 1], x_bis_[:, 0] + x_bis_[:, 2]), dim=1)
        del inputs, down_x, std, mean, mask
        if self.recon_only:
            return x_bis_
        elif self.seg_only:
            return x
        else:
            return (x, x_bis_) if self.recon else (x, None)
