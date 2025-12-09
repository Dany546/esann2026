import io

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from matplotlib.gridspec import GridSpecFromSubplotSpec
from PIL import Image

from cfg import *
from utils import *


def hide_axis(ax, y_title, i):
    if i == 0:
        # Hide x-axis completely
        ax.get_xaxis().set_visible(False)

        # Hide y-axis ticks and tick labels, but keep title
        ax.tick_params(axis="y", left=False, labelleft=False)

        # Hide all spines (borders)
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_ylabel(y_title)
    else:
        ax.axis("off")


def plot_sample_grid(
    mse,
    corr,
    smse,
    mrsmse,
    val_inputs,
    val_output,
    val_recon,
    val_labels,
    lum_cont_struct,
    run,
    model,
):
    if DATASET == "Brats":
        vmin = -1
        vmax = 1
        ncol = 4
    else:
        vmin = -1
        vmax = 1
        ncol = 1

    names = ["Background"] + class_names
    class_set = wandb.Classes(
        [{"name": name, "id": int(i)} for i, name in enumerate(names)]
    )
    class_labels = {i: name for i, name in enumerate(names)}  # ["nothing"] + list()
    # labels = torch.arange(val_labels.shape[0]).view(val_labels.shape[0], 1,1)
    labels = val_labels.argmax(0)
    labels = labels.numpy().astype("uint8")
    # output = torch.arange(val_labels.shape[0]).view(val_labels.shape[0], 1,1)
    output = val_output.argmax(0)
    output = output.numpy().astype("uint8")
    step__ = val_inputs.shape[-1] // 10
    table = []
    for idx in np.arange(step__, val_inputs.shape[-1] - 1, step__):
        mask_img = wandb.Image(
            (((val_inputs[0][..., idx] + 1) * 255) // 2).cpu().numpy().astype("uint8"),
            masks={
                "label": {"mask_data": labels[..., idx], "class_labels": class_labels},
                "prediction": {
                    "mask_data": output[..., idx],
                    "class_labels": class_labels,
                },
            },
            classes=class_set,
        )
        table.append(mask_img)
    return table


def plot_uq(mc_data, de_data, inputs, labels, run, model, dropout_levels=None):
    datas = [*mc_data, de_data]
    names = ["Background"] + class_names
    class_set = wandb.Classes(
        [{"name": name, "id": int(i)} for i, name in enumerate(names)]
    )
    class_labels = {i: name for i, name in enumerate(names)}  # ["nothing"] + list()
    for ib in range(len(inputs)):
        Table = None
        table = []
        depth = np.argmax(labels[ib][-1].sum(dim=(-3, -2)).cpu())
        lab = labels[ib].argmax(0)
        lab = (
            torch.concat([lab[..., depth] for d in range(inputs.shape[1])], dim=0)
            .numpy()
            .astype("uint8")
        )
        data = torch.concat([d[..., depth] for d in inputs[ib]], dim=0)
        mask_img = (((data.cpu() + 1) * 255) // 2).numpy()
        scale_ = [d[ib].max() for d in datas]
        names = ["MC_" + str(d) for d in dropout_levels]
        names += ["DE"]
        lab = np.concatenate([lab for d in range(datas[0].shape[1] + 1)], axis=1)
        for idx, data in enumerate(datas):
            data = data[ib][..., depth]
            if data.dim() == 3:
                data = torch.concat([d for d in data], dim=1)
                data = torch.concat([data for _ in range(inputs.shape[1])], dim=0)
            data = (data * 255 / (scale_[idx] + 1e-6)).cpu().numpy()
            data = np.concatenate([mask_img, data], axis=1)
            table.append(
                wandb.Image(
                    data.astype("uint8"),
                    masks={
                        "label": {"mask_data": lab, "class_labels": class_labels},
                    },
                    classes=class_set,
                )
            )

        if Table is None:
            Table = wandb.Table(columns=["Id", *names])
            Table.add_data(str(ib), *table)
        else:
            Table.add_data(str(ib), *table)

    run.log({"UQ plot": Table})


def plot_a_sample(
    mse,
    smse,
    val_inputs,
    val_output,
    val_output2,
    val_recon2,
    val_recon,
    val_labels,
    lum_cont_struct,
    model,
):
    table = wandb.Table(columns=["ID", "Image"])

    names = ["Background"] + class_names
    class_set = wandb.Classes(
        [{"name": name, "id": int(i)} for i, name in enumerate(names)]
    )

    class_labels = {i: name for i, name in enumerate(names)}  # ["nothing"] + list()
    # labels = torch.arange(val_labels.shape[0]).view(val_labels.shape[0], 1,1)
    labels = val_labels.argmax(0)
    labels = (
        torch.concat([labels for d in range(val_inputs.shape[0])], dim=0)
        .numpy()
        .astype("uint8")
    )
    # output = torch.arange(val_labels.shape[0]).view(val_labels.shape[0], 1,1)
    output = val_output.argmax(0)
    output = (
        torch.concat([output for d in range(val_inputs.shape[0])], dim=0)
        .numpy()
        .astype("uint8")
    )
    output2 = val_output2.argmax(0)
    output2 = output2.numpy().astype("uint8")
    data = torch.concat([d for d in val_inputs], dim=0)
    mask_img = wandb.Image(
        (((data.cpu() + 1) * 255) // 2).numpy().astype("uint8"),
        masks={
            "label": {"mask_data": labels, "class_labels": class_labels},
            "prediction": {"mask_data": output, "class_labels": class_labels},
            "prediction 2": {"mask_data": output2, "class_labels": class_labels},
        },
        classes=class_set,
    )
    table.add_data("Input", mask_img)
    if model.recon:
        datas = [val_recon, val_recon2]
        names = ["reconstruction", "reconstruction 2"]
        for idx, data in enumerate(datas):
            data = torch.concat([d for d in data], dim=0)
            mask_img = wandb.Image(
                ((data.cpu() + 1) * 255 / 2).numpy().astype("uint8"),
                masks={
                    "label": {"mask_data": labels, "class_labels": class_labels},
                    "prediction": {"mask_data": output, "class_labels": class_labels},
                    "prediction 2": {
                        "mask_data": output2,
                        "class_labels": class_labels,
                    },
                },
                classes=class_set,
            )
            table.add_data(names[idx], mask_img)
        datas = [mse]
        datas += [l for l in lum_cont_struct]
        names = ["se", "ssim-lum", "ssim-cont", "ssim-struct"]
        for idx, data in enumerate(datas):
            data = torch.concat([d for d in data], dim=0)
            mask_img = wandb.Image(
                (data * 255 / data.max()).cpu().numpy().astype("uint8"),
                masks={
                    "label": {"mask_data": labels, "class_labels": class_labels},
                    "prediction": {"mask_data": output, "class_labels": class_labels},
                    "prediction 2": {
                        "mask_data": output2,
                        "class_labels": class_labels,
                    },
                },
                classes=class_set,
            )
            table.add_data(names[idx], mask_img)

    datas = [s for s in smse]
    datas = datas if not model.recon else datas + [(mse.cpu() * (smse[1].cpu())) ** 0.5]
    scale_ = np.max([d.max() for d in datas])
    names = ["background-sse"] + [c + "-sse" for c in class_names] + ["ms-se"]
    names = names if not model.recon else names + ["Interaction"]
    for idx, data in enumerate(datas):
        if data.dim() == 3:
            data = torch.concat([d for d in data], dim=0)
        mask_img = wandb.Image(
            (data * 255 / scale_).cpu().numpy().astype("uint8"),
            masks={
                "label": {"mask_data": labels, "class_labels": class_labels},
                "prediction": {"mask_data": output, "class_labels": class_labels},
                "prediction 2": {"mask_data": output2, "class_labels": class_labels},
            },
            classes=class_set,
        )
        table.add_data(names[idx], mask_img)

    return table


def plot_a_sample_plt(
    corr,
    val_inputs,
    val_output,
    val_recon,
    val_labels,
    model,
):
    nrow = 6
    if DATASET == "Brats":
        vmin = -1
        vmax = 1
        ncol = 4
    else:
        vmin = -1
        vmax = 1
        ncol = 1

    fig = plt.figure(figsize=(10, 16), dpi=200, layout="compressed")
    gs = fig.add_gridspec(1, 2)
    subgs = GridSpecFromSubplotSpec(
        nrow, ncol, subplot_spec=gs[0]
    ).get_topmost_subplotspec()
    subfig1 = fig.add_subfigure(subgs)
    if model.recon:
        corr_mask = corr.clone()
        corr_mask = torch.ones_like(corr_mask) * (
            (corr_mask > 0.6).type(corr_mask.type())
        )
        for i in range(ncol):
            ax = subfig1.add_subplot(nrow, ncol, i + 1 + 4 * ncol)
            ax.imshow(
                val_recon[i].cpu(),
                cmap="gray",
                interpolation="none",
                vmin=vmin,
                vmax=vmax,
            )
            hide_axis(ax, "reconstruction", i)

    for i in range(ncol):
        ax = subfig1.add_subplot(nrow, ncol, i + 1 + 5 * ncol)
        ax.imshow(
            val_inputs[i], cmap="gray", interpolation="none", vmin=vmin, vmax=vmax
        )
        hide_axis(ax, "Inputs", i)
    # Last row: center 3 images
    # Use grid spec to span middle columns
    mask = (val_inputs[i] > -1).any(1).unsqueeze(1)
    nlabel = val_labels.shape[0]
    nlabel_cols = int(np.ceil(nlabel / nrow))
    nlabel_row = int(np.ceil(nlabel / nlabel_cols))
    subgs = GridSpecFromSubplotSpec(
        nlabel_row, nlabel_cols, subplot_spec=gs[1]
    ).get_topmost_subplotspec()
    subfig2 = fig.add_subfigure(subgs)
    for i in range(nlabel):
        ax = subfig2.add_subplot(nrow, nlabel_cols, i + 1)
        ax.imshow(
            val_labels[i] * mask, cmap="gray", interpolation="none", vmin=0, vmax=1
        )
        ax.imshow(val_output[i] * mask, alpha=0.5, interpolation="none", vmin=0, vmax=1)
        ax.axis("off")

    # Save the plot to a BytesIO buffer
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return Image.open(buf)


def plot_outputs(val_loader, model, metric_store, epoch, run, mode, ind=None):
    plt.close("all")
    idx = (
        ind if ind is not None else np.random.choice(np.arange(len(val_loader.dataset)))
    )
    val_data = val_loader.dataset.__getitem__(idx)
    if isinstance(val_data, list):  # output of RandCropByLabelClassesd
        val_data = val_data[0]
    val_inputs, val_labels = (
        val_data["image"].to(device),
        val_data["label"].to(device),
    )
    depth = np.argmax(val_labels[1:].sum(dim=(0, -3, -2)).cpu())
    # POOL = nn.AvgPool3d(kernel_size=2, stride=2)
    with torch.autocast("cuda", enabled=VAL_AMP), torch.no_grad():
        model.recon_only = False
        model.seg_only = False
        mse, corr, smse, mrsmse, val_recon, lum_cont_struct = [None] * 6
        val_output, val_recon = model(val_inputs.unsqueeze(0))
        val_output = val_output[0]
        rsmse = ((val_output[-1:].nan_to_num() - val_labels.float()) ** 2)[..., depth]
        mask = (val_inputs > -1).any(0).unsqueeze(0).type(val_inputs.type())
        if model.recon:
            val_recon = val_recon * mask + (mask - 1)
            val_output2, val_recon2 = model(val_recon)
            val_output2 = val_output2[0]
            val_recon = val_recon[0]
            lum_cont_struct = compute_local_stats(
                val_recon.unsqueeze(0).nan_to_num(), val_inputs.unsqueeze(0), plot=True
            )
            lum_cont_struct = [lum[0][..., depth] for lum in lum_cont_struct]
            val_recon = val_recon[..., depth].nan_to_num()
            mse = (val_recon - val_inputs[..., depth]).abs()
            val_recon2 = val_recon2 * mask + (mask - 1)
            val_recon2 = val_recon2[0]
            val_recon2 = val_recon2[..., depth].nan_to_num()
        else:
            val_recon2 = val_recon = val_inputs[..., depth]
            val_output2 = val_output
        mrsmse = torch.mean(rsmse, dim=0, keepdim=True)
        if model.recon:
            corr = torch.sqrt(mrsmse * mse)  # /(mrsmse**2 + mse**2) # should be all 0
            mse = mse**2
        smse = torch.cat((rsmse, mrsmse), dim=0)

        if model.multiclass:
            val_output = val_output.argmax(0)
            val_output2 = val_output2.argmax(0)
        else:
            val_output = val_output[-1].squeeze(0) > 0.5
            val_output2 = val_output2[-1].squeeze(0) > 0.5

        val_output = F.one_hot(val_output.long(), num_classes=num_classes).permute(
            3, 0, 1, 2
        )
        val_output2 = F.one_hot(val_output2.long(), num_classes=num_classes).permute(
            3, 0, 1, 2
        )

    val_inputs = val_inputs.cpu()
    val_output = (val_output * mask).cpu().nan_to_num()
    val_output2 = (val_output2 * mask).cpu().nan_to_num()
    val_labels = val_labels.cpu()
    smse = smse.cpu().nan_to_num()
    mrsmse = mrsmse.cpu().nan_to_num()

    # Log the image
    suffix = "_" + mode
    if ind is None:  # log to wandb
        image = plot_a_sample_plt(
            corr,
            val_inputs[..., depth],
            val_output[..., depth],
            val_recon,
            val_labels[..., depth],
            model,
        )
        run.log({"chart" + suffix: wandb.Image(image)}, step=epoch)

        table = plot_a_sample(
            mse,
            smse,
            val_inputs[..., depth],
            val_output[..., depth],
            val_output2[..., depth],
            val_recon2,
            val_recon,
            val_labels[..., depth],
            lum_cont_struct,
            model,
        )
        run.log({f"{mode} epoch {epoch + 1}": table}, step=epoch)

        metric_names = [*metric_store.metrics.keys()]
        table_array = [metric_store.metrics[mname] for mname in metric_names]

        # print([(m,len(t)) for m,t in zip(metric_names,table_array)])
        table_array = np.nan_to_num(np.array(table_array)).T
        table = wandb.Table(columns=metric_names, data=table_array)

        run.log({"Metrics" + suffix: table}, step=epoch)

    else:  # save img
        row = plot_sample_grid(
            mse,
            corr,
            smse,
            mrsmse,
            val_inputs,
            val_output,
            val_recon,
            val_labels,
            lum_cont_struct,
            run,
            model,
        )
        return row
