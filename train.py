from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from models import get_model, normalize_model_name
from utils import (
    AverageMeter,
    EarlyStopping,
    class_counts,
    create_dataloaders,
    ensure_dir,
    get_device,
    save_json,
    set_seed,
    to_jsonable,
)


@dataclass
class TrainConfig:
    data_dir: Path = Path("chest_xray")
    output_dir: Path = Path("outputs")
    model_name: str = "densenet121"
    epochs: int = 20
    batch_size: int = 16
    image_size: int = 512
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    contrast_alpha: float = 0.1
    contrast_temperature: float = 0.2
    patience: int = 5
    min_delta: float = 1e-4
    num_workers: int = 0
    pretrained: bool = True
    freeze_backbone: bool = False
    amp: bool = True
    seed: int = 42
    device: str = "auto"


def train_model(config: TrainConfig) -> Path:
    config.model_name = normalize_model_name(config.model_name)
    if config.contrast_alpha < 0:
        raise ValueError(f"contrast_alpha must be non-negative, got {config.contrast_alpha}")
    if config.contrast_temperature <= 0:
        raise ValueError(
            f"contrast_temperature must be greater than 0, got {config.contrast_temperature}"
        )
    if config.model_name == "cbam_resnet50" and config.contrast_alpha > 0 and config.batch_size < 2:
        raise ValueError("cbam_resnet50 contrastive training requires batch_size >= 2")
    set_seed(config.seed)
    device = get_device(config.device)
    run_dir = ensure_dir(Path(config.output_dir) / config.model_name)
    checkpoint_path = run_dir / "best_model.pt"

    dataloaders, datasets = create_dataloaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
        contrastive_train=config.model_name == "cbam_resnet50",
    )
    save_json(
        {
            "config": config,
            "train_counts": class_counts(datasets["train"]),
            "val_counts": class_counts(datasets["val"]),
            "class_to_idx": datasets["train"].class_to_idx,
        },
        run_dir / "run_config.json",
    )

    model = get_model(
        model_name=config.model_name,
        num_outputs=1,
        pretrained=config.pretrained,
        freeze_backbone=config.freeze_backbone,
        image_size=config.image_size,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    early_stopping = EarlyStopping(patience=config.patience, min_delta=config.min_delta, mode="min")

    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")
    history: List[Dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc, train_bce_loss, train_contrast_loss = train_one_epoch(
            model=model,
            dataloader=dataloaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=config.amp,
            contrast_alpha=config.contrast_alpha if config.model_name == "cbam_resnet50" else 0.0,
            contrast_temperature=config.contrast_temperature,
            progress_desc=f"[{config.model_name}] epoch {epoch:03d}/{config.epochs} train",
        )
        val_loss, val_acc, val_auc, _, _ = evaluate(
            model=model,
            dataloader=dataloaders["val"],
            criterion=criterion,
            device=device,
            progress_desc=f"[{config.model_name}] epoch {epoch:03d}/{config.epochs} val",
        )
        scheduler.step(val_loss)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_bce_loss": train_bce_loss,
            "train_contrast_loss": train_contrast_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_metrics)
        log_message = (
            f"[{config.model_name}] epoch {epoch:03d}/{config.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_auc={val_auc:.4f}"
        )
        if config.model_name == "cbam_resnet50":
            log_message += (
                f" train_bce_loss={train_bce_loss:.4f} "
                f"train_contrast_loss={train_contrast_loss:.4f}"
            )
        print(log_message)

        is_best = early_stopping.step(val_loss)
        if is_best:
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=config,
                class_to_idx=datasets["train"].class_to_idx,
                metrics=epoch_metrics,
            )

        if early_stopping.should_stop:
            print(f"[{config.model_name}] early stopping at epoch {epoch}")
            break

    save_json(history, run_dir / "training_history.json")
    plot_training_history(history, run_dir / "training_curves.png", config.model_name)
    return checkpoint_path


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    contrast_alpha: float = 0.0,
    contrast_temperature: float = 0.2,
    progress_desc: Optional[str] = None,
) -> Tuple[float, float, float, float]:
    model.train()
    loss_meter = AverageMeter()
    bce_loss_meter = AverageMeter()
    contrast_loss_meter = AverageMeter()
    correct = 0
    total = 0

    progress = _progress_bar(dataloader, progress_desc)
    try:
        for batch in progress:
            if len(batch) == 3:
                images, guided_images, labels = batch
            else:
                images, labels = batch
                guided_images = None

            images = images.to(device, non_blocking=True)
            targets = labels.float().to(device, non_blocking=True)
            if guided_images is not None:
                guided_images = guided_images.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                if guided_images is not None and contrast_alpha > 0.0:
                    logits, image_projection = model.forward_with_projection(images)
                    logits = logits.view(-1)
                    _, guided_projection = model.forward_with_projection(guided_images)
                    bce_loss = criterion(logits, targets)
                    contrast_loss = nt_xent_loss(
                        image_projection,
                        guided_projection,
                        temperature=contrast_temperature,
                    )
                    loss = bce_loss + contrast_alpha * contrast_loss
                else:
                    logits = model(images).view(-1)
                    bce_loss = criterion(logits, targets)
                    loss = bce_loss
                    contrast_loss = None

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            probabilities = torch.sigmoid(logits.detach())
            predictions = (probabilities >= 0.5).long()
            correct += (predictions.cpu() == labels).sum().item()
            total += labels.size(0)
            loss_meter.update(loss.item(), images.size(0))
            bce_loss_meter.update(bce_loss.item(), images.size(0))
            if contrast_loss is not None:
                contrast_loss_meter.update(contrast_loss.item(), images.size(0))
            _update_progress_bar(
                progress,
                loss_meter.avg,
                correct / total,
                bce_loss_meter.avg,
                contrast_loss.item() if contrast_loss is not None else None,
            )
    finally:
        _close_progress_bar(progress)

    return loss_meter.avg, correct / total, bce_loss_meter.avg, contrast_loss_meter.avg


def nt_xent_loss(
    image_projection: torch.Tensor,
    guided_projection: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    batch_size = image_projection.size(0)
    projections = torch.cat([image_projection, guided_projection], dim=0).float()
    logits = torch.matmul(projections, projections.T) / temperature
    self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(self_mask, torch.finfo(logits.dtype).min)
    targets = torch.arange(2 * batch_size, device=logits.device)
    targets = (targets + batch_size) % (2 * batch_size)
    return nn.functional.cross_entropy(logits, targets)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    progress_desc: Optional[str] = None,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    loss_meter = AverageMeter()
    y_true = []
    y_prob = []
    correct = 0
    total = 0

    progress = _progress_bar(dataloader, progress_desc)
    try:
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            targets = labels.float().to(device, non_blocking=True)

            logits = model(images).view(-1)
            loss = criterion(logits, targets)
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).long().cpu()

            y_true.extend(labels.numpy().tolist())
            y_prob.extend(probabilities.cpu().numpy().tolist())
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            loss_meter.update(loss.item(), images.size(0))
            _update_progress_bar(progress, loss_meter.avg, correct / total)
    finally:
        _close_progress_bar(progress)

    y_true_array = np.asarray(y_true)
    y_prob_array = np.asarray(y_prob)
    auc = roc_auc_score(y_true_array, y_prob_array) if len(np.unique(y_true_array)) == 2 else float("nan")
    return loss_meter.avg, correct / total, auc, y_true_array, y_prob_array


def _progress_bar(iterable, desc: Optional[str]):
    if tqdm is None or desc is None:
        return iterable
    return tqdm(iterable, desc=desc, dynamic_ncols=True, leave=False)


def _update_progress_bar(
    progress,
    loss: float,
    accuracy: float,
    bce_loss: Optional[float] = None,
    contrast_loss: Optional[float] = None,
) -> None:
    if hasattr(progress, "set_postfix"):
        postfix = {"loss": f"{loss:.4f}", "acc": f"{accuracy:.4f}"}
        if bce_loss is not None:
            postfix["bce"] = f"{bce_loss:.4f}"
        if contrast_loss is not None:
            postfix["contrast"] = f"{contrast_loss:.4f}"
        progress.set_postfix(postfix)


def _close_progress_bar(progress) -> None:
    if hasattr(progress, "close"):
        progress.close()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: TrainConfig,
    class_to_idx: Dict[str, int],
    metrics: Dict[str, float],
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_name": config.model_name,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": to_jsonable(asdict(config)),
        "class_to_idx": class_to_idx,
        "metrics": metrics,
    }
    torch.save(checkpoint, path)


def plot_training_history(history: List[Dict[str, float]], output_path: Path, model_name: str) -> None:
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    has_contrast_loss = any(row.get("train_contrast_loss", 0.0) > 0.0 for row in history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train total")
    if has_contrast_loss:
        axes[0].plot(epochs, [row["train_bce_loss"] for row in history], label="train BCE")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val BCE")
    axes[0].set_title(f"{model_name} loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_acc"] for row in history], label="train acc")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="val acc")
    axes[1].plot(epochs, [row["val_auc"] for row in history], label="val AUROC")
    axes[1].set_title(f"{model_name} metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
