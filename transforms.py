import numpy as np
import torch
import torch.nn.functional as F
from monai.transforms import (
    Compose,
    MapTransform,
    SpatialPad,
)


class ConvertToMultiChannelBasedOnBratsClassesd(MapTransform):
    """
    Convert labels to multi channels based on brats classes:
    label 1 is the peritumoral edema
    label 2 is the GD-enhancing tumor
    label 3 is the necrotic and non-enhancing tumor core
    The possible classes are TC (Tumor core), WT (Whole tumor)
    and ET (Enhancing tumor).
    """

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            result = []
            # merge label 2 and label 3 to construct TC
            result.append(torch.logical_or(d[key] == 2, d[key] == 3))
            # merge labels 1, 2 and 3 to construct WT
            result.append(
                torch.logical_or(
                    torch.logical_or(d[key] == 2, d[key] == 3), d[key] == 1
                )
            )
            # label 2 is ET
            result.append(d[key] == 2)
            d[key] = torch.cat(result, axis=0).float()
        return d


class Resize_Brats(MapTransform):
    def __init__(self, *args, p_size=(64, 64, 64), **kwargs):
        super(Resize_Brats, self).__init__(*args, **kwargs)
        self.Resize_image = Compose(
            [
                # Resize((imgsz[0], imgsz[1], -1), size_mode='all', mode="trilinear", anti_aliasing=True),
                SpatialPad(spatial_size=p_size, mode="constant", constant_values=-1),
            ]
        )
        self.Resize_label = Compose(
            [
                # Resize((imgsz[0], imgsz[1], -1), size_mode='all', mode="nearest", anti_aliasing=False),
                SpatialPad(spatial_size=p_size, mode="constant", constant_values=0),
            ]
        )

    def __call__(self, data):
        d = dict(data)
        key = "image"
        result = torch.stack(
            [self.Resize_image(d[key][dd, ...]) for dd in range(len(d[key]))], dim=0
        )
        del d[key]
        d[key] = result
        d["label"] = self.Resize_label(d["label"])
        return d


class Tile(MapTransform):
    def __init__(self, *args, num_classes=1, **kwargs):
        super(Tile, self).__init__(*args, **kwargs)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            d[key] = np.concatenate([d[key] for _ in range(4)], axis=0)
        return d


class OneHot(MapTransform):
    def __init__(self, *args, num_classes=5, **kwargs):
        super(OneHot, self).__init__(*args, **kwargs)
        self.num_classes = num_classes  # num_classes  # adds background

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            shift = (d[key] < 0).any()
            if shift:
                d[key] = d[key] + 1
            if d[key].dim() == 5:
                d[key] = d[key].squeeze(1)
            result = F.one_hot(d[key].long(), num_classes=self.num_classes).permute(
                4, 0, 1, 2, 3
            )
            if shift:
                result = result[1:]
            d[key] = (
                result.squeeze(1).contiguous().type(d[key].type())
            )  # removes background labels
        return d


class CatLabels(MapTransform):
    def __call__(self, data):
        d = dict(data)
        result = []
        type_ = d["label"].type()
        for key in self.keys:
            result.append(d[key] if len(d[key].shape) == 4 else d[key].unsqueeze(0))
            d[key] = None
        result = torch.cat(result, dim=0).contiguous().type(type_)
        d["label"] = result
        return d


class RAS(MapTransform):
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            d[key] = d[key].permute(0, 1, 3, 4, 2).contiguous()
        return d


def extract_surface(mask, ksize=3):
    """
    Extract surface voxels
    """
    dims = 3
    kernel_shape = (mask.shape[-4], 1) + (ksize,) * dims
    kernel = torch.ones(kernel_shape, device=mask.device)
    pad = ksize // 2

    # convolution counts neighbors inside mask
    neighbors = F.conv3d(mask.float(), kernel, padding=pad, groups=mask.shape[-4])

    # voxel is surface if it's inside mask but has at least 1 neighbor outside
    surface = (mask == 1) & (neighbors < kernel.sum())

    return surface.type(mask.type())


class Surface_and_distance(MapTransform):
    def __init__(self, *args, img_key: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.img_key = img_key

    def __call__(self, data):
        d = dict(data)
        image = self.img_key
        for key in self.keys:
            non_zero_map = (d[image] > -1).any(0, keepdim=True)
            # surface = find_boundaries(d[key].numpy(), mode='inner') & non_zero_map.numpy().astype(bool)
            surface = extract_surface(d[key]) * non_zero_map
            # distance = distance_transform_edt(~surface)
            d[key + "_surface"] = surface  # torch.from_numpy(surface)
            d[key + "_distance"] = torch.zeros_like(d[key + "_surface"])
        return d


class CenterCropByLabelClassesd(MapTransform):
    def __init__(self, *args, spatial_size=[], **kwargs):
        super().__init__(*args, **kwargs)
        self.spatial_size = spatial_size

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            coords = torch.argwhere(d["label"][1:].sum(0))
            center = coords.type(d["label"].type()).mean(dim=0)
            D = d["label"].shape[-1] // 2
            try:
                D = int(np.round(center[-1]))
            except Exception as err:
                print(err)
            S = self.spatial_size[-1]
            result = torch.zeros_like(d[key])[..., :S]
            result[
                ...,
                S // 2 - (D - max(D - S // 2, 0)) : S // 2
                + (min(D + S // 2, d[key].shape[-1]) - D),
            ] = d[key][..., max(D - S // 2, 0) : min(D + S // 2, d[key].shape[-1])]
            del d[key]
            d[key] = result

        return d


class Print(MapTransform):
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            print(d[key].shape, d[key].min(), d[key].max(), torch.unique(d[key]))
        return d


class Remove_background(MapTransform):
    """
    removes overlap between pseudo-tumor class and other classes
    """

    def __call__(self, data):
        d = dict(data)
        d["image"] = d["image"] * d["mask_image"] + (d["mask_image"] - 1)
        del d["mask_image"]
        return d


class Remove_blabel(MapTransform):
    """
    removes overlap between pseudo-tumor calss and other classes
    """

    def __init__(self, *args, DATASET="", **kwargs):
        super.__init__(*args, **kwargs)
        self.dataset = DATASET

    def __call__(self, data):
        DATASET = self.dataset
        d = dict(data)
        if DATASET == "pancreas":
            return d
        else:
            img, label = self.keys
            if DATASET == "Brats":
                idx = 0
                keep = d[label][idx].unsqueeze(0)  # [1:3]
            elif DATASET == "LUNG":
                keep = d[label]
                d[img] = d[img]
            elif DATASET == "ABDO1k":
                mask = d[label][-1].unsqueeze(0)
                d[label][:-1] = d[label][:-1] * (1 - mask)
                keep = d[label][
                    1:
                ]  # torch.concat([d[label][1:-2], d[label][-1:]], dim=0)
                bckg = ((d[img] > -1).sum(0, keepdim=True) > 0).float() - (
                    keep != 0
                ).float().sum(0, keepdim=True)
                bckg = (bckg > 0).type(keep.type())
                del d[label]
                d[label] = torch.concat([bckg, keep], dim=0)
            else:
                keep = d[label]
            bckg = ((d[img] > -1).sum(0, keepdim=True) > 0).float() - (
                keep != 0
            ).float().sum(0, keepdim=True)
            bckg = (bckg > 0).type(keep.type())  # triple check

            del d[label]
            d[label] = torch.concat([bckg, keep], dim=0)

            return d
