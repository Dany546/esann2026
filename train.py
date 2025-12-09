import argparse
import gc
import os
import time

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from cfg import *
from data import get_loader, preprocess_data
from torch_utils import checkpoint_training, get_optimizer, try_load_checkpoint
from Unet_model import LiteSegResNet3D
from utils import *
from validation import validate


@hydra.main(config_path=".", config_name="cfg")
def train(cfg: DictConfig):
    random_seed = cfg.random_seed
    bs = cfg.bs

    if DATASET == "Brats":
        data_dir = root_dir + "/data_brain"
    elif DATASET == "BTCV":
        data_dir = root_dir + "/BTCV"
    else:
        data_dir = root_dir
    if os.path.exists(data_dir + "/validation.npy") and os.path.exists(
        data_dir + "/training.npy"
    ):
        # data already preprocessed
        print("Loading old data ...")
    else:
        # preprocess dataset to reduce loading time
        print("Loading and preprocessing ...")
        preprocess_data("validation")
        preprocess_data("training")

    train_loader, train_loader_for_val, val_loader = get_loader(
        DATASET, patch=PATCH, fold=cfg.fold
    )

    model = LiteSegResNet3D(cfg=cfg, **model_args)
    model_eval = LiteSegResNet3D(cfg=cfg, **model_args)

    optimizer = get_optimizer(cfg, model)
    model = model.to(device)
    model, optimizer, start_epoch = try_load_checkpoint(
        cfg, model, optimizer, random_seed
    )
    start_epoch = 0
    ###############################################################################

    wandb.login(key="xxxxxxxxxxxxxxxxx")
    run = wandb.init(
        entity="xxxxxxxx",
        project="Unet",
        dir=log_dir,
        name=f"{DATASET} {cfg.model.recon} {cfg.model.res_dropout_prob} {cfg.fold} {start_epoch}",
        notes="",
        tags=[],
        config={
            "random_seed": random_seed,
            "batch_size": bs,
            "fold": cfg.fold,
            "bs": bs,
            **cfg.model,
        },
        config_include_keys=[],
    )

    step = 0
    segmentation_loss = 0
    reconstruction_loss = 0
    vq_loss = 0
    pbar = tqdm(
        range(start_epoch, cfg.max_epochs),
        total=int(cfg.max_epochs - start_epoch),
        unit="epoch",
    )
    for epoch in pbar:
        if DEBUGGING:  # or epoch==9: # or (DATASET in ("ABDO1k")): #epoch==0 and  or (epoch<val_interval and (epoch +1)%10==0 and (not (epoch + 1)%val_interval==0))
            # checkpoint_training(cfg, model, optimizer, epoch, random_seed)
            validate(
                cfg,
                model,
                model_eval,
                optimizer,
                val_loader,
                run,
                epoch,
                save=False,
            )

        epoch_start = time.time()
        print("-" * 10)
        print(f"epoch {epoch + 1}/{max_epochs}")
        model.train()
        b_step = 1e-6
        epoch_loss = 0
        epoch_segmentation_loss = 0
        epoch_reconstruction_loss = 0
        epoch_vq_loss = 0
        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            unit="batch",
            miniters=48,
            desc=f"Epoch {epoch + 1}",
            disable=DEBUGGING,
        )
        for ib, batch_data in pbar:
            torch.cuda.empty_cache()
            gc.collect()
            step += 1
            inputs, labels = (
                batch_data["image"].to(device),
                batch_data["label"].to(device),
            )
            if (ib == len(train_loader) - 1) and (
                inputs.shape[0] < bs
            ):  #  or (b_step*nbs)/bs>92*4:
                print("dropping last batches")
                break
            with torch.autocast("cuda", enabled=AMP):
                x_bis_ = 0
                (segmentation_loss, reconstruction_loss, _, x_bis_, pred1) = model(
                    inputs,
                    labels,
                    segmentation_loss,
                    reconstruction_loss,
                    0,
                    noise=False,
                )
                if model.recon:
                    reconstruction_loss = model.mse(x_bis_, inputs, labels)
                del x_bis_
            if (step * bs) % nbs == 0:
                segmentation_loss = segmentation_loss * bs / nbs
                reconstruction_loss = reconstruction_loss * bs / nbs
                vq_loss = vq_loss * bs / nbs
                loss = (
                    S * segmentation_loss + R * reconstruction_loss + 0.01 * vq_loss
                )
                # loss = S *  # + 0.1 * vq_loss + 0.1 *similarity #
                stepped = optimizer.step(
                    loss, model
                )  # , (reconstruction_loss, reconstruction_loss_2)) #, regularisation = 0.1 * vq_loss)
                if stepped:
                    epoch_loss += loss.item()
                    if isinstance(segmentation_loss, torch.Tensor):
                        segmentation_loss = segmentation_loss.item()
                    epoch_segmentation_loss += segmentation_loss
                    if isinstance(vq_loss, torch.Tensor):
                        epoch_vq_loss += vq_loss.item()
                    if model.recon:
                        epoch_reconstruction_loss += reconstruction_loss.item()
                    b_step += 1
                    if int(b_step) % 5 == 0:
                        pbar.set_postfix(
                            **{
                                "loss": epoch_loss / b_step,
                                "seg": epoch_segmentation_loss / b_step,
                                "recon": epoch_reconstruction_loss / b_step,
                                "vq": epoch_vq_loss / b_step,
                            }
                        )
                segmentation_loss = 0
                reconstruction_loss = 0
                vq_loss = 0
                loss = 0
            del inputs, labels

        torch.cuda.empty_cache()
        gc.collect()
        epoch_loss /= b_step
        epoch_segmentation_loss /= b_step
        epoch_reconstruction_loss /= b_step
        epoch_vq_loss /= b_step
        print(
            f"epoch {epoch + 1} average loss: {epoch_loss:.4f} {epoch_segmentation_loss:.4f} {epoch_reconstruction_loss:.4f} {epoch_vq_loss:.4f}"
        )
        print(
            f"time consuming of epoch {epoch + 1} is: {(time.time() - epoch_start):.4f}"
        )
        run.log(
            {
                "loss": epoch_loss,
                "segmentation_loss": epoch_segmentation_loss,
                "reconstruction_loss": epoch_reconstruction_loss,
                "vq_loss": epoch_vq_loss,
            },
            step=epoch,
        )
        group_names = ["Biases_LR", "Weights_LR", "Norm_LR"]
        run.log(
            {
                group_name: param_group["lr"]
                for group_name, param_group in zip(
                    group_names, optimizer.optimizer.param_groups
                )
            },
            step=epoch,
        )
        checkpoint_training(cfg, model, optimizer, epoch, random_seed)
        if (epoch + 1) > (max_epochs - 10):
            print("SAVING")
            ckp = {
                "model": model.float().state_dict(),
                "model_args": model_args,
                "epoch": epoch,
                "random_seed": cfg.random_seed,
            }
            suffix = ""  # "_uns" # "_enc" #
            torch.save(
                ckp,
                os.path.join(
                    root_dir,
                    f"models/model_{cfg.dataset}_{cfg.random_seed}_{epoch}_{model.res_dropout_prob}_{model.res_dropout_prob_recon}_{model.dropout_prob}_{model.recon}_{cfg.recon_only}{suffix}.pth",
                ),
            )
        if ((epoch + 1) % val_interval == 0) and not (epoch + 1) > (
            cfg.max_epochs - 10
        ):
            try:
                validate(
                    cfg,
                    model,
                    model_eval,
                    optimizer,
                    val_loader,
                    run,
                    epoch,
                    random_seed=random_seed,
                    save=(epoch + 1) % val_interval == 0,
                )
            except Exception as err:
                print(err)
    if not (epoch + 1) % val_interval == 0:
        validate(
            cfg,
            model,
            model_eval,
            optimizer,
            val_loader,
            run,
            epoch,
            random_seed=random_seed,
        )
