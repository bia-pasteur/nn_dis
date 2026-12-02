#!/usr/bin/env python3
"""
Training of the network
"""

import os
import random
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import dataclasses
import json
from pathlib import Path

import jsonargparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import network
from config import TrainConfig
from experiments.src.plot_functions import save_loss_curves
from scripts.dataset import (
    TractionDataset,
    get_intensity_transforms,
    get_spatial_transforms,
)


def update_log(log_dict: dict, update: dict) -> None:
    """
    Updating the log dictionaries

    Args:
        log_dict (dict): Current log dictionary
        update (dict): New logs to add
    """
    for k, v in update.items():
        if k in log_dict:
            log_dict[k].append(v)
        else:
            log_dict[k] = [v]


def save_loss_curves(
    logs_train: dict,
    logs_validation: dict,
    output_dir: str | Path,
):
    """
    Save a live plot of the training and validation losses, regenerated at
    every epoch so the PNG can be opened and refreshed while training runs.

    Args:
        logs_train (dict): Accumulated training logs (one list per key).
        logs_validation (dict): Accumulated validation logs.
        output_dir (str | Path): Directory where the PNG is written.
    """
    epochs = np.arange(1, len(logs_train.get("loss", [])) + 1)
    if epochs.size == 0:
        return

    palette = [
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    ]

    fig, (ax_total, ax_comp) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.patch.set_facecolor("white")

    ax_total.plot(
        epochs,
        logs_train["loss"],
        color=palette[0],
        linewidth=1.8,
        label="train",
    )
    ax_total.plot(
        epochs,
        logs_validation["loss"],
        color=palette[1],
        linewidth=1.8,
        label="val",
    )
    ax_total.set_ylabel("total loss")
    ax_total.set_yscale("symlog")
    ax_total.set_title("Training progress")
    ax_total.legend(frameon=False)
    ax_total.grid(alpha=0.25, linewidth=0.5)
    ax_total.tick_params(colors="#666666", labelsize=9)

    components = ["loss_mse", "loss_grad", "loss_hess", "loss_gt", "loss_strain"]
    for i, key in enumerate(components):
        if logs_train.get(key):
            ax_comp.plot(
                epochs,
                logs_train[key],
                color=palette[i % len(palette)],
                linewidth=1.5,
                label=f"train {key}",
            )
        if logs_validation.get(key):
            ax_comp.plot(
                epochs,
                logs_validation[key],
                color=palette[i % len(palette)],
                linewidth=1.5,
                linestyle="--",
                alpha=0.6,
                label=f"val {key}",
            )
    ax_comp.set_xlabel("epoch")
    ax_comp.set_ylabel("component loss")
    ax_comp.set_yscale("symlog")
    ax_comp.legend(frameon=False, fontsize=7, ncols=2)
    ax_comp.grid(alpha=0.25, linewidth=0.5)
    ax_comp.tick_params(colors="#666666", labelsize=9)

    fig.tight_layout()
    fig.savefig(Path(output_dir) / "loss_curves.png", dpi=120)
    plt.close(fig)


def epoch_(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    image_loss_fn: nn.Module,
    grad_loss_fn: nn.Module,
    hessian_loss_fn: nn.Module,
    gt_loss_fn: nn.Module,
    strain_loss_fn: nn.Module,
    loss_weights: list[float],
    device: str = "cuda",
    training: bool = True,
    weight_mask: float | None = 0.5,
    reduce_log: bool = False,
    reduction: str = "mean",
) -> float:
    """
    Performs one training epoch.

    Args:
        model (nn.Module): Model.
        dataloader (torch.utils.data.DataLoader): Dataloader.
        optimizer (torch.optim.Optimizer): Optimizer.
        image_loss_fn (nn.Module): Data similarity part of the loss.
        grad_loss_fn (nn.Module): Gradient regularization part of the loss.
        hessian_loss_fn (nn.Module): Hessian regularization part of the loss.
        gt_loss_fn (nn.Module): Supervised part of the loss.
        loss_weights (list[float]): Weights of each part of the loss.
        device (str, optional): Devide. Defaults to "cuda".
        training (bool, optional): Whether we are in training mode or validation mode. Defaults to True.
        weight_mask (float | None, optional): Weight of the mask in the case where the image similarity loss is masked. Defaults to 0.5.
        reduce_log (bool, optional): Whether to compute the average of the logs. Defaults to False.
        reduction (str, optional): Reduction to use in the loss computations. Defaults to "mean".

    Returns:
        float: _description_
    """

    log = {
        "index": [],
        "loss": [],
        "loss_mse": [],
        "loss_grad": [],
        "loss_hess": [],
        "loss_gt": [],
        "loss_strain": [],
        "max_dis": [],
        "avg_dis": [],
    }

    if training:
        model.train()

    else:
        model.eval()

    for idx, batch in enumerate(iter(dataloader)):
        if training:
            optimizer.zero_grad()

        # Move to device in training loop (not dataloader/dataset!)
        ref = batch["ref"].to(device)
        moving = batch["moving"].to(device)
        mask = batch["mask"].to(device)
        u_gt = batch["u_gt"].to(device)
        mask_gt = batch["mask_gt"].to(device)
        spacing = batch["spacing"].to(device)

        # Get the displacement and the warped ref image from the model
        displacement, warped_moving = model(ref, moving, return_warped_moving=True)

        img_loss = image_loss_fn(
            ref,
            warped_moving,
            mask,
            reduction=reduction,
            weight_mask=weight_mask,
        )

        grad_loss = grad_loss_fn(displacement)
        hessian_loss = hessian_loss_fn(displacement)
        gt_loss = gt_loss_fn(
            pred=displacement, target=u_gt, mask=mask_gt, spacing=spacing
        )
        strain_loss = strain_loss_fn(pred=displacement, target=u_gt, mask=mask_gt)

        loss = (
            loss_weights[0] * img_loss
            + loss_weights[1] * grad_loss
            + loss_weights[2] * hessian_loss
            + loss_weights[3] * gt_loss
            + loss_weights[4] * strain_loss
        )

        if training:
            loss.backward()
            optimizer.step()

        log["index"].append(idx)
        log["loss"].append(loss.item())
        log["loss_mse"].append(img_loss.item())
        log["loss_grad"].append(grad_loss.item())
        log["loss_hess"].append(hessian_loss.item())
        log["loss_gt"].append(gt_loss.item())
        log["loss_strain"].append(strain_loss.item())
        log["max_dis"].append(np.max(np.abs(displacement.detach().cpu().numpy())))
        log["avg_dis"].append(np.mean(displacement.detach().cpu().numpy()))

    return (
        {k: np.mean(v) for k, v in log.items() if k != "index"}
        if not reduce_log
        else log
    )


def seed_everything(seed: int) -> int:
    """
    Enforce the same seed on every random aspect of the model.

    Args:
        seed (int): Seed.

    Returns:
        int: Seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def compute_gt_weight(
    epoch: int,
    base_weight: float,
    decay: bool,
    start_epoch: int,
    end_epoch: int,
    final_weight: float = 0.0,
) -> float:
    """
    Compute the weight of the supervision part of the loss at a given epoch.

    Args:
        epoch (int): Epoch.
        base_weight (float): Initial weight for supervision.
        decay (bool): Whether a decay is applied during training.
        start_epoch (int): Epoch where the decay starts.
        end_epoch (int): Epoch where the decay ends.
        final_weight (float, optional): Final weight for supervision, after decay. Defaults to 0.0.

    Returns:
        float: Weight for superivison at the epoch.
    """
    if not decay or epoch < start_epoch:
        return base_weight
    if epoch >= end_epoch:
        return final_weight

    progress = (epoch - start_epoch) / (end_epoch - start_epoch)
    return base_weight + (final_weight - base_weight) * progress


def main(train_config: TrainConfig):
    """
    Main entry for training

    Args:
        train_config (TrainConfig): Config file for trainign.
    """
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    seed_everything(train_config.seed)

    # Create model
    if train_config.model_type == "iso":
        model = network.models.NetworkPairwise(
            ndim=3,
            ref_channels=1,
            moving_channels=1,
            features=train_config.features,
            flow_multiplier=train_config.flow_multiplier,
        ).to(device)

    elif train_config.model_type == "aniso":
        model = network.models.NetworkPairwiseAnisotropic(
            ndim=3,
            ref_channels=1,
            moving_channels=1,
            features=train_config.features,
            flow_multiplier=train_config.flow_multiplier,
        ).to(device)

    else:
        raise ValueError(
            f"The type can only be iso or aniso. Got {train_config.model_type}"
        )

    # Setup losses and optimizer
    image_loss_fn = network.losses.MSE()
    grad_loss_fn = network.losses.SpatialGradient("l2")
    hessian_loss_fn = network.losses.SpatialHessian("l2")
    gt_loss_fn = network.losses.GT_comp()
    strain_loss_fn = network.losses.StrainComp()

    loss_weights = [
        train_config.warp_param,
        train_config.alpha_param,
        train_config.beta_param,
        train_config.gt_param,
        train_config.strain_param,
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config.lr)

    train_dataset = TractionDataset(
        Path(train_config.train_data),
        spatial_transforms=get_spatial_transforms(),
        intensity_transforms=get_intensity_transforms(),
        channel=train_config.channel,
        mask=train_config.mask,
        default_spacing=(4.0, 1.0, 1.0),
        path_gt=Path(train_config.path_gt),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        num_workers=train_config.workers,
        shuffle=True,
    )

    validation_dataset = TractionDataset(
        Path(train_config.val_data),
        channel=train_config.channel,
        mask=train_config.mask,
        path_gt=Path(train_config.path_gt),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=train_config.batch_size,
        num_workers=train_config.workers,
    )

    # Create output directory
    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Record the config (including the seed) alongside the run
    (output_dir / "train_config.json").write_text(
        json.dumps(dataclasses.asdict(train_config), indent=2)
    )

    logs_train, logs_validation = {}, {}
    best_loss = float("inf")
    for epoch in tqdm(range(train_config.epochs), desc="Epochs"):
        current_gt_weight = compute_gt_weight(
            epoch=epoch,
            base_weight=train_config.gt_param,
            decay=train_config.gt_decay,
            start_epoch=train_config.gt_decay_start_epoch,
            end_epoch=train_config.gt_decay_end_epoch,
            final_weight=0.0,
        )
        loss_weights[3] = current_gt_weight

        epoch_log_train = epoch_(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            image_loss_fn=image_loss_fn,
            grad_loss_fn=grad_loss_fn,
            hessian_loss_fn=hessian_loss_fn,
            gt_loss_fn=gt_loss_fn,
            strain_loss_fn=strain_loss_fn,
            loss_weights=loss_weights,
            device=device,
            training=True,
            reduction=train_config.reduction,
        )

        with torch.no_grad():
            epoch_log_validation = epoch_(
                model=model,
                dataloader=validation_loader,
                optimizer=optimizer,
                image_loss_fn=image_loss_fn,
                grad_loss_fn=grad_loss_fn,
                hessian_loss_fn=hessian_loss_fn,
                gt_loss_fn=gt_loss_fn,
                strain_loss_fn=strain_loss_fn,
                loss_weights=loss_weights,
                device=device,
                training=False,
                reduction=train_config.reduction,
            )

        epoch_log_train["gt_weight"] = current_gt_weight
        epoch_log_validation["gt_weight"] = current_gt_weight

        update_log(logs_train, epoch_log_train)
        update_log(logs_validation, epoch_log_validation)

        pd.DataFrame.from_dict(logs_train).to_csv(output_dir / "logs_train.csv")
        pd.DataFrame.from_dict(logs_validation).to_csv(
            output_dir / "logs_validation.csv"
        )

        # Live loss curves (PNG overwritten at every epoch)
        save_loss_curves(logs_train, logs_validation, output_dir)

        avg_loss = epoch_log_validation["loss"]

        # Save periodic checkpoints
        if (epoch + 1) % train_config.save_every == 0:
            checkpoint_path = output_dir / f"checkpoint_epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}", flush=True)

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = output_dir / "best.pt"
            torch.save(model.state_dict(), best_path)

    # Save final model
    final_path = output_dir / "final.pt"
    torch.save(model.state_dict(), final_path)
    print(f"Final model saved to {final_path}")


if __name__ == "__main__":
    jsonargparse.auto_cli(main, as_positional=False)
