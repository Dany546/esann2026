import os

import torch
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import (
    AsDiscreted,
    CenterSpatialCropd,
    Compose,
    Invertd,
    LoadImaged,
    RandCropByLabelClassesd,
    RandFlipd,
    SpatialPadd,
)

from transforms import CenterCropByLabelClassesd, Remove_blabel, Surface_and_distance

os.environ["WANDB_MODE"] = "online"

###### Settings
DEBUGGING = False
DATASET = "Brats"
# DATASET = "LUNG"
# DATASET = "BTCV"
DATASET = "ABDO1k"
# DATASET = "pancreas"

MODEL = DATASET
# MODEL = "ABDO1k"

####### data directories
directory = (
    "/globalscratch/ucl/irec/darimez/abdo1k"
    if DATASET == "ABDO1k"
    else "/globalscratch/ucl/irec/darimez/monai"
)
directory = "/globalscratch/ucl/irec/darimez/lung" if DATASET == "LUNG" else directory
directory = (
    "/globalscratch/ucl/irec/darimez/pancreas" if DATASET == "pancreas" else directory
)
# directory = os.environ["$LOCALSCRATCH"] + f"{os.sep}" + DATASET
if directory is not None:
    os.makedirs(directory, exist_ok=True)
root_dir = directory

#### data
orig_shape = (
    (240, 240, 155) if DATASET == "Brats" else (512, 512, 256)
)  # (128, 128, 64) #   # (128, 128, 64) #
imgsz = (
    192,
    192,
    112,
)  # if DATASET=="Brats" else (448, 448, 192) # (112, 112, 48) # (448, 448, 192) # (112, 112, 48) #
rsf = 2.0  # orig_shape[0]/imgsz[0]
num_classes = 3 if DATASET == "Brats" else 14
num_classes = 2
class_names = ["tumor"]  # ["TC", "WT", "ET"]
class_weights = [1, 1]
if DATASET == "ABDO1k":
    num_classes = 6
    class_names = ["liver", "kidney", "spleen", "pancreas", "tumor"]  # [:1]
    class_weights = [1, 1, 4, 4, 8]  # [:1] # [:2]
    # class_weights = [1] + class_weights
    num_classes_ = 6
elif DATASET == "pancreas":
    num_classes = 3
    class_names = ["pancreas", "tumor"]
    class_weights = [1, 1]
    # class_weights = [1] + class_weights
    num_classes_ = 3
elif DATASET == "LUNG":
    num_classes = 2
    class_names = ["tumor"]
    class_weights = [1]
    class_weights = [1] + class_weights

num_classes_ = 2
if MODEL == "ABDO1k":
    num_classes_ = 6
elif MODEL == "pancreas":
    num_classes_ = 3
elif MODEL == "LUNG":
    num_classes_ = 2

num_workers = 8
persistent_workers = True if num_workers > 1 else False

####### training
recon_only = False
# recon = True or recon_only
max_epochs = 2000 if DATASET == "BTCV" else 40  # 110 40
val_interval = 30  # if DATASET=="BTCV" else 200
PATCH = False and DATASET == "ABDO1k"
instance = True
NNUNET = False
nbs = 2
bs = 2
vbs = 1
# nbs = bs = vbs = 2
S = 1  # segmentation loss
R = 1  # reconstruction loss
AMP = True
VAL_AMP = False or AMP
p_size = (
    128,
    128,
    96,
)  # (112, 112, 64) # if DATASET=="Brats" else (96, 96, 32) # (48,48,48) # (112, 112, 48) # 48
if DATASET in ("LUNG", "pancreas", "ABDO1k"):
    p_size = (160, 160, 64)
"""
if DATASET in ("ABDO1k"):
    p_size = (192, 192, 64)
"""
###### model
model_args = {
    "blocks_down": [2, 2, 2, 2],  # [1, 2, 2, 4],
    "blocks_up": [2, 2, 2, 2],  # [1, 1, 1], , 4
    "init_filters": 64,
    "max_filters": 320,
    "in_channels": 4 if MODEL == "Brats" else 1,
    "out_channels": num_classes_ - 1 if MODEL in ("Brats", "LUNG") else num_classes_,
    "dropout_prob": 0.0,
}

if DEBUGGING:
    val_interval = 1
    bs = 8  # if recon else 2
    nbs = 16
    num_workers = 8
    persistent_workers = False
    model_args["blocks_down"] = [1, 1, 1, 1]
    model_args["init_filters"] = 4
    p_size = (32, 32, 32)
    AMP = VAL_AMP = True

    os.environ["WANDB_MODE"] = "disabled"

assert nbs % bs == 0, "Nominal batch size must be a multiple of bs"

########### log directories
log_dir = "/auto/home/users/d/a/darimez/MIRO/UNET/logs"
# os.makedirs(log_dir + f"/images{'/recon/' if recon else '/'}", exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(DEVICE)
# enable cuDNN benchmark
torch.backends.cudnn.benchmark = True
# torch.backends.cudnn.enabled = False

### dataset transforms
if True:
    base_transform = [
        LoadImaged(keys=["image", "label"], reader="NumpyReader"),
        Remove_blabel(keys=["image", "label"], DATASET=DATASET),
    ]
    """
    if DATASET=="pancreas":
        base_transform = [
                          LoadImaged(keys=["image", "label"], reader="NumpyReader"),

                        ]
    el
    """
    base_transform2 = []
    if DATASET in ("pancreas", "ABDO1k", "LUNG"):
        ratios = [1e-6, 1, 1] if DATASET == "pancreas" else [1e-6, 1]
        ratios = [1e-6, 1, 1, 4, 4, 8] if DATASET == "ABDO1k" else ratios
        base_transform2 = [
            CenterSpatialCropd(
                keys=["image", "label"], roi_size=[p_size[0], p_size[1], -1]
            ),
            RandCropByLabelClassesd(
                keys=["image", "label"],
                label_key="label",
                spatial_size=[-1, -1, p_size[-1]],
                ratios=ratios,
                num_classes=num_classes_,
                num_samples=1,
            ),
        ]
    else:
        base_transform2 = [
            CenterSpatialCropd(keys=["image", "label"], roi_size=p_size),
        ]

    train_transform_patch = Compose(
        [
            *base_transform,
            *base_transform2,
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        ]
    )
    if DATASET == "Brats":
        base_transform = [
            LoadImaged(keys=["image", "label"], reader="NumpyReader"),
            Remove_blabel(keys=["image", "label"], DATASET=DATASET),
        ]
        patch__ = False
        if patch__:
            train_transform = Compose(
                [
                    *base_transform,
                    RandCropByLabelClassesd(
                        keys=["image", "label"],
                        label_key="label",
                        spatial_size=[
                            8,
                            8,
                            8,
                        ],  # [p_size[0]//4, p_size[1]//4, p_size[2]//4],
                        ratios=[1, 1],
                        num_classes=num_classes_,
                        num_samples=1,
                    ),
                    Surface_and_distance(keys=["label"], img_key="image"),
                ]
            )
        else:
            train_transform = Compose(
                [
                    *base_transform,
                    CenterSpatialCropd(keys=["image", "label"], roi_size=p_size),
                    Surface_and_distance(keys=["label"], img_key="image"),
                ]
            )

        val_transform = Compose(
            [
                *base_transform,
                CenterSpatialCropd(keys=["image", "label"], roi_size=p_size),
                Surface_and_distance(keys=["label"], img_key="image"),
            ]
        )
    else:
        train_transform = Compose(
            [
                *base_transform,
                SpatialPadd(
                    keys=["image"],
                    spatial_size=[p_size[0], p_size[0], p_size[-1] * 2],
                    mode="constant",
                    constant_values=-1,
                ),
                SpatialPadd(
                    keys=["label"],
                    spatial_size=[p_size[0], p_size[0], p_size[-1] * 2],
                    mode="constant",
                    constant_values=0,
                ),
                Surface_and_distance(keys=["label"], img_key="image"),
                CenterCropByLabelClassesd(
                    keys=["image", "label_surface", "label_distance", "label"],
                    spatial_size=[p_size[0], p_size[0], p_size[-1] * 2],
                ),
            ]
        )
        val_transform = Compose(
            [
                *base_transform,
                SpatialPadd(
                    keys=["image"],
                    spatial_size=[p_size[0], p_size[0], p_size[-1] * 2],
                    mode="constant",
                    constant_values=-1,
                ),
                SpatialPadd(
                    keys=["label"],
                    spatial_size=[p_size[0], p_size[0], p_size[-1] * 2],
                    mode="constant",
                    constant_values=0,
                ),
                Surface_and_distance(keys=["label"], img_key="image"),
                CenterCropByLabelClassesd(
                    keys=["image", "label_surface", "label_distance", "label"],
                    spatial_size=[p_size[0], p_size[0], p_size[-1] * 2],
                ),
            ]
        )
val_org_transforms = Compose(
    [
        LoadImaged(keys=["image", "label"], reader="NumpyReader"),
    ]
)
post_transforms = Compose(
    [
        Invertd(
            keys="pred",
            transform=val_org_transforms,
            orig_keys="image",
            meta_keys="pred_meta_dict",
            orig_meta_keys="image_meta_dict",
            meta_key_postfix="meta_dict",
            nearest_interp=False,
            to_tensor=True,
            device="cpu",
        ),
        # Activations(sigmoid=True),
        AsDiscreted(
            keys="pred",
            threshold=0.5 if DATASET == "Brats" else None,
            argmax=False if DATASET == "Brats" else True,
        ),
    ]
)

invert_aug = Compose(
    [
        Invertd(
            keys="pred",
            transform=val_org_transforms,
            orig_keys="image",
            meta_keys="pred_meta_dict",
            orig_meta_keys="image_meta_dict",
            meta_key_postfix="meta_dict",
            nearest_interp=False,
            to_tensor=True,
            device="cpu",
        ),
    ]
)

### for validation
dice_metric = DiceMetric(
    include_background=True, reduction="none", num_classes=num_classes
)
dice_metric2 = DiceMetric(
    include_background=True, reduction="none", num_classes=num_classes
)
loss_function = DiceLoss(
    smooth_nr=0,
    smooth_dr=1e-5,
    squared_pred=False,
    to_onehot_y=False,
    sigmoid=True,
    reduction="mean",
)
mse = torch.nn.MSELoss(reduction="none")
