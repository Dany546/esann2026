import json
import os

import numpy as np
from monai.apps import DecathlonDataset
from monai.data import (
    CacheDataset,
    DataLoader,
    load_decathlon_datalist,
)
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    CropForegroundd,
    EnsureTyped,
    ForegroundMaskd,
    HistogramNormalized,
    LoadImaged,
    Orientationd,
    RandCropByLabelClassesd,
    Remove_background,
    Resized,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)
from tqdm import tqdm

from cfg import DATASET
from transforms import (
    CatLabels,
    ConvertToMultiChannelBasedOnBratsClassesd,
    OneHot,
    Tile,
)
from utils import *


def make_data_json(path, seed=None, save_path=None):
    save_path = path if save_path is None else save_path
    if os.path.exists(save_path + "/dataset.json"):
        print(f"json file already exists")
    else:
        if DATASET == "ABDO1k":
            test, val, train = (0, 115, 600)
            files_ = sorted(os.listdir(path + "/labels"))
            train_images = [
                {
                    "image": path + "/images/" + img.replace(".nii", "_0000.nii"),
                    "label": path + "/labels/" + img,
                    "tumor_label": path + "/tumor_labels/" + img,
                }
                for img in files_[val + test :]
                if int(img.split(".nii")[0][-4:]) <= 773
            ]
            val_images = [
                {
                    "image": path + "/images/" + img.replace(".nii", "_0000.nii"),
                    "label": path + "/labels/" + img,
                    "tumor_label": path + "/tumor_labels/" + img,
                }
                for img in files_[test : val + test]
            ]
            test_images = [
                {
                    "image": path + "/images/" + img.replace(".nii", "_0000.nii"),
                    "label": path + "/labels/" + img,
                    "tumor_label": path + "/tumor_labels/" + img,
                }
                for img in files_[:test]
            ]
            print(len(test_images), len(val_images), len(train_images))
            data_json = {
                "description": f"{path}",
                "labels": {
                    "0": "background",
                    "1": "liver",
                    "2": "kidney",
                    "3": "spleen",
                    "4": "pancreas",
                    "5": "tumor",
                },
                "licence": "yt",
                "modality": {"0": "CT"},
                "name": "AbdoCT1k",
                "numTest": test,
                "numTraining": val + train,
                "tensorImageSize": "3D",
                "test": test_images,
                "training": train_images,
                "validation": val_images,
            }
        elif DATASET == "LUNG":
            test, val, train = (0, 102, 320)
            files_ = [
                "imagesTr/" + img for img in os.listdir(os.path.join(path, "imagesTr"))
            ]
            files_ += [
                "imagesTs/" + img for img in os.listdir(os.path.join(path, "imagesTs"))
            ]
            files_ = sorted(files_)
            # files_ = [f for f in files_ if f.endswith("_seg.npy")] # labels
            train_images = [
                {
                    "image": path + "/" + img,
                    "label": path
                    + "/"
                    + img.replace("_0000.nii", ".nii")
                    .replace("imagesTr", "labelsTr")
                    .replace("imagesTs", "labelsTs"),
                }
                for img in files_[val + test :]
            ]
            val_images = [
                {
                    "image": path + "/" + img,
                    "label": path
                    + "/"
                    + img.replace("_0000.nii", ".nii")
                    .replace("imagesTr", "labelsTr")
                    .replace("imagesTs", "labelsTs"),
                }
                for img in files_[test : val + test]
            ]
            test_images = []
            print(len(test_images), len(val_images), len(train_images))
            data_json = {
                "description": f"{path}",
                "labels": {
                    "0": "background",
                    "1": "GTV",
                },
                "licence": "yt",
                "modality": {"0": "CT"},
                "name": "Lung",
                "numTest": test,
                "numTraining": val + train,
                "tensorImageSize": "3D",
                "test": test_images,
                "training": train_images,
                "validation": val_images,
            }
        elif DATASET == "Brats":
            test, val, train = (0, 96, 388)
            files_ = sorted(os.listdir(path))
            files_ = [f for f in files_ if f.endswith("_seg.npy")]  # labels
            # random.seed(seed)
            # random.shuffle(files_)
            train_images = [
                {
                    "image": path + "/" + img.replace("_seg", ""),
                    "label": path + "/" + img,
                }
                for img in files_[val + test :]
            ]
            val_images = [
                {
                    "image": path + "/" + img.replace("_seg", ""),
                    "label": path + "/" + img,
                }
                for img in files_[test : val + test]
            ]
            test_images = []
            print(len(test_images), len(val_images), len(train_images))
            data_json = {
                "description": f"{path}",
                "labels": {
                    "0": "background",
                    "1": "Edema",
                    "2": "Tumor",
                    "3": "Enhancing tumor",
                },
                "licence": "yt",
                "modality": {"0": "CT"},
                "name": "Brats",
                "numTest": test,
                "numTraining": val + train,
                "tensorImageSize": "3D",
                "test": test_images,
                "training": train_images,
                "validation": val_images,
            }
        with open(save_path + "/dataset.json", "w") as file:
            json.dump(data_json, file)


def preprocess_data(dataset):
    if DATASET == "Brats":
        data_dir = root_dir + "/data_brain"
    elif DATASET == "BTCV":
        data_dir = root_dir + "/BTCV"
    else:
        data_dir = root_dir

    if os.path.exists(data_dir + "/{dataset}.npy"):
        # data already loaded and preprocessed -> skip
        print(f"{dataset}.npy already created")
    else:
        # creates dataset
        transforms = [
            LoadImaged(
                keys=["image", "label"],
                image_only=False,
                ensure_channel_first=True,
                allow_missing_keys=True,
            ),
        ]

        if DATASET == "ABDO1k":
            transforms = [
                LoadImaged(
                    keys=["image", "label", "tumor_label"],
                    image_only=False,
                    ensure_channel_first=True,
                ),
                OneHot(keys="label", num_classes=5),
                CatLabels(keys=["label", "tumor_label"]),
                Orientationd(keys=["image", "label"], axcodes="RAS"),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=-550,
                    a_max=250,
                    b_min=-1.0,
                    b_max=1.0,
                    clip=True,
                ),
                ForegroundMaskd(
                    keys=["image"],
                    threshold=1,
                    invert=True,
                    new_key_prefix="mask_",
                ),
                Spacingd(
                    keys=["image", "label", "mask_image"],
                    pixdim=(2, 2, 2),
                    mode=("trilinear", "nearest", "nearest"),
                ),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=0.125,
                    a_max=1,
                    b_min=-0.99,
                    b_max=1.0,
                    clip=True,
                ),
                Remove_background(keys=["image"]),
                SpatialPadd(
                    keys=["image"],
                    spatial_size=p_size,
                    mode="constant",
                    constant_values=-1,
                ),
                SpatialPadd(
                    keys=["label"],
                    spatial_size=p_size,
                    mode="constant",
                    constant_values=0,
                ),
                CenterSpatialCropd(
                    keys=["image", "label"], roi_size=(p_size[0], p_size[0], -1)
                ),
                EnsureTyped(keys=["image", "label"]),
            ]
            if "patch" in dataset:
                transforms += [
                    SpatialPadd(
                        keys=["image"],
                        spatial_size=orig_shape,
                        mode="constant",
                        constant_values=-1,
                    ),
                    SpatialPadd(
                        keys=["label"],
                        spatial_size=orig_shape,
                        mode="constant",
                        constant_values=0,
                    ),
                    RandCropByLabelClassesd(
                        keys=["image", "label"],
                        label_key="label",
                        spatial_size=p_size,  # [orig_shape[0], orig_shape[1], imgsz[-1]],
                        ratios=[0] + [1e-6] * 4 + [5],
                        num_classes=6,
                        num_samples=16,
                    ),
                ]
            transforms = Compose(transforms)
            make_data_json(data_dir)
            datalist = load_decathlon_datalist(
                data_dir + "/dataset.json",
                True,
                dataset.replace("_new", "").replace("_patch", ""),
            )
            data = CacheDataset(
                data=datalist,
                transform=transforms,
                cache_num=24,
                cache_rate=0.0,
                num_workers=num_workers,
            )
        elif DATASET == "BTCV":
            transforms += [
                Orientationd(keys=["image", "label"], axcodes="RAS"),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=-175,
                    a_max=250,
                    b_min=0,
                    b_max=1.0,
                    clip=True,
                ),
                CropForegroundd(
                    keys=["image", "label"], source_key="image", allow_smaller=True
                ),
                OneHot(keys="label", num_classes=13),
                EnsureTyped(keys=["image", "label"]),
            ]
            transforms = Compose(transforms)
            datalist = load_decathlon_datalist(
                data_dir + "/dataset_0.json", True, dataset
            )
            data = CacheDataset(
                data=datalist,
                transform=transforms,
                cache_num=24,
                cache_rate=0.0,
                num_workers=num_workers,
            )
        elif DATASET == "Brats":
            transforms += [
                Orientationd(keys=["image", "label"], axcodes="RAS"),
                ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
                ForegroundMaskd(
                    keys=["image"],
                    threshold=-1e-5,
                    invert=True,
                    new_key_prefix="mask_",
                ),
                Tile(keys="mask_image"),
                HistogramNormalized(
                    keys=["image"],
                    num_bins=256,
                    min=1e-3,
                    max=1,
                    mask_key="mask_image",
                ),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=0,
                    a_max=1,
                    b_min=-1.0,
                    b_max=1.0,
                    clip=True,
                ),
                SpatialPadd(
                    keys=["image"],
                    spatial_size=orig_shape,
                    mode="constant",
                    constant_values=-1,
                ),
                SpatialPadd(
                    keys=["label"],
                    spatial_size=orig_shape,
                    mode="constant",
                    constant_values=0,
                ),
                ForegroundMaskd(
                    keys=["image"],
                    threshold=1,
                    invert=True,
                    new_key_prefix="mask_",
                ),
                Resized(
                    keys=["image"],
                    spatial_size=(p_size[0], p_size[0], -1),
                    size_mode="all",
                    mode=("trilinear"),
                    anti_aliasing=True,
                ),
                Resized(
                    keys=["mask_image"],
                    spatial_size=(p_size[0], p_size[0], -1),
                    size_mode="all",
                    mode=("nearest"),
                    anti_aliasing=True,
                ),
                Remove_background(keys=["image"]),
                Resized(
                    keys=["label"],
                    spatial_size=(p_size[0], p_size[0], -1),
                    size_mode="all",
                    mode=("nearest"),
                ),
                CenterSpatialCropd(keys=["image", "label"], roi_size=p_size),
                # NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
                EnsureTyped(keys=["image", "label"]),
            ]
            # make_data_json(data_dir, seed=seed)
            transforms = Compose(transforms)
            data = DecathlonDataset(
                root_dir=root_dir,
                task="Task01_BrainTumour",
                transform=transforms,
                section=dataset.replace("_new", "")
                .replace("_patch", "")
                .replace("_lowres", ""),
                download=True,
                num_workers=num_workers,
                cache_rate=0.0,
            )
        elif DATASET == "pancreas":
            transforms += [
                Orientationd(keys=["image", "label"], axcodes="RAS"),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=-550,
                    a_max=250,
                    b_min=-1.0,
                    b_max=1.0,
                    clip=True,
                ),
                ForegroundMaskd(
                    keys=["image"],
                    threshold=1,
                    invert=True,
                    new_key_prefix="mask_",
                ),
                Spacingd(
                    keys=["image", "label", "mask_image"],
                    pixdim=(2, 2, 2),
                    mode=("trilinear", "nearest", "nearest"),
                ),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=0.125,
                    a_max=1,
                    b_min=-0.99,
                    b_max=1.0,
                    clip=True,
                ),
                Remove_background(keys=["image"]),
                SpatialPadd(
                    keys=["image"],
                    spatial_size=p_size,
                    mode="constant",
                    constant_values=-1,
                ),
                SpatialPadd(
                    keys=["label"],
                    spatial_size=p_size,
                    mode="constant",
                    constant_values=0,
                ),
                CenterSpatialCropd(
                    keys=["image", "label"], roi_size=(p_size[0], p_size[0], -1)
                ),
                OneHot(keys="label", num_classes=3),
                EnsureTyped(keys=["image", "label"]),
            ]
            transforms = Compose(transforms)
            data = DecathlonDataset(
                root_dir=root_dir,
                task="Task07_Pancreas",
                transform=transforms,
                section=dataset,
                download=True,
                num_workers=num_workers,
                cache_rate=0.0,
                val_frac=0.2907,
            )
            """
              ResampleToMatchd(
                    keys=["mask_image"],
                    key_dst=["image"],
                    mode=("nearest"),
              ),
            """
        elif DATASET == "LUNG":
            transforms += [
                Orientationd(
                    keys=["image", "label"], axcodes="ARS"
                ),  # RAS(keys=["image","label"]),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=-550,
                    a_max=250,
                    b_min=-1.0,
                    b_max=1.0,
                    clip=True,
                ),
                ForegroundMaskd(
                    keys=["image"],
                    threshold=1,
                    invert=True,
                    new_key_prefix="mask_",
                ),
                Spacingd(
                    keys=["image", "label", "mask_image"],
                    pixdim=(2, 2, 2),
                    mode=("trilinear", "nearest", "nearest"),
                ),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=0.125,
                    a_max=1,
                    b_min=-0.99,
                    b_max=1.0,
                    clip=True,
                ),
                Remove_background(keys=["image"]),
                SpatialPadd(
                    keys=["image"],
                    spatial_size=p_size,
                    mode="constant",
                    constant_values=-1,
                ),
                SpatialPadd(
                    keys=["label"],
                    spatial_size=p_size,
                    mode="constant",
                    constant_values=0,
                ),
                CenterSpatialCropd(
                    keys=["image", "label"], roi_size=(p_size[0], p_size[0], -1)
                ),
                EnsureTyped(keys=["image", "label"]),
            ]
            transforms = Compose(transforms)
            make_data_json(
                "/CECI/proj/uclouvain/miro/NSCLC_GTV_nnunet/nnUNet_raw/Dataset053_GTV/",
                save_path=data_dir,
            )
            datalist = load_decathlon_datalist(
                data_dir + "/dataset.json", True, dataset
            )
            data = CacheDataset(
                data=datalist,
                transform=transforms,
                cache_num=24,
                cache_rate=0.0,
                num_workers=num_workers,
            )
        # Output folder for checkpointed data
        os.makedirs(data_dir + f"/{dataset}/", exist_ok=True)
        data_dict = []

        def path(x, fname):
            return data_dir + f"/{dataset}/{fname}_{x}.npz"

        # Save each transformed sample
        count = 0
        for items in tqdm(data, total=len(data)):
            if not isinstance(items, list):
                items = [items]
            patch_idx = 0
            for item in items:
                image, label, fname = (
                    item["image"],
                    item["label"],
                    item["image_meta_dict"]["filename_or_obj"],
                )
                count += 1
                img_path = path("image", fname)
                label_path = path("label", fname)
                np.savez_compressed(img_path, image=image.numpy())
                np.savez_compressed(label_path, label=label.numpy())
                data_dict.append({"image": img_path, "label": label_path})
                patch_idx += 1

        np.save(data_dir + f"/{dataset}", data_dict)


def split_dict(d, n=0):
    # items = list(d.items())
    # k, m = divmod(len(items), n)
    k = 96
    i = n - 1
    return d[i * k : (i + 1) * k], [*d[: i * k], *d[(i + 1) * k :]]


def get_data(ext):
    data_dir = root_dir + "/data_brain"
    ext = "_lowres"
    data = np.load(data_dir + f"/training{ext}.npy", allow_pickle=True)
    val_data = np.load(data_dir + f"/validation{ext}.npy", allow_pickle=True)
    return data, val_data


def get_loader(
    dataset: str,
    patch: bool = True,
    bs: int = bs,
    shuffle: bool = True,
    seed: int = 0,
    fold: int = 0,
):
    ext = ""
    print(dataset, root_dir, dataset == "Brats", str(dataset) == "Brats")
    if dataset == "Brats":
        data_dir = root_dir + "/data_brain"
        ext = "_lowres"
    elif dataset == "BTCV":
        data_dir = root_dir + "/BTCV"
    elif dataset == "LUNG":
        data_dir = root_dir
    elif dataset == "pancreas":
        data_dir = root_dir
    else:
        data_dir = root_dir

    if dataset == "Brats":
        data, val_data = get_data(ext)
        val_train_data = np.load(data_dir + f"/training{ext}.npy", allow_pickle=True)
    else:
        data = np.load(data_dir + f"/training{ext}.npy", allow_pickle=True)
        val_train_data = np.load(data_dir + f"/training{ext}.npy", allow_pickle=True)
        val_data = np.load(data_dir + f"/validation{ext}.npy", allow_pickle=True)
        if dataset in ("pancreas"):
            data = [*data, *data, *data]
        if dataset in ("LUNG"):
            data = [*data, *data]

    train_ds = CacheDataset(
        val_train_data,
        transform=train_transform,
        cache_num=10,
        cache_rate=0.0,
        num_workers=1,
        progress=False,
    )
    train_loader_for_val = DataLoader(
        train_ds,
        batch_size=vbs,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=False,
    )
    del train_ds
    train_ds = CacheDataset(
        data,
        transform=train_transform_patch,
        cache_rate=0.0,
        num_workers=1,
        progress=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=num_workers,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=persistent_workers,
    )
    val_ds = CacheDataset(
        val_data, transform=val_transform, cache_rate=0.0, num_workers=1, progress=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=vbs,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=False,
        pin_memory=False,
    )
    return train_loader, train_loader_for_val, val_loader
