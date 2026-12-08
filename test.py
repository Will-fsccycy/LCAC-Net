import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torchvision import transforms

from models import (
    get_gradcam_reshape_transform,
    get_gradcam_target_layer,
    get_model,
    normalize_model_name,
)
from train import evaluate
from utils import (
    IMAGE_EXTENSIONS,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    build_transforms,
    create_test_loader,
    ensure_dir,
    get_device,
    save_json,
    validate_binary_classes,
)


@dataclass
class TestConfig:
    data_dir: Path = Path("chest_xray")
    output_dir: Path = Path("outputs")
    model_name: str = "densenet121"
    checkpoint_path: Path = Path("outputs/densenet121/best_model.pt")
    batch_size: int = 16
    image_size: int = 512
    num_workers: int = 0
    threshold: float = 0.5
    device: str = "auto"


@dataclass
class GradCAMConfig:
    data_dir: Path = Path("chest_xray")
    output_dir: Path = Path("outputs")
    model_name: str = "densenet121"
    checkpoint_path: Path = Path("outputs/densenet121/best_model.pt")
    image_size: int = 512
    splits: Tuple[str, ...] = ("train", "val", "test")
    threshold: float = 0.5
    alpha: float = 0.45
    device: str = "auto"


def evaluate_checkpoint(config: TestConfig) -> Dict[str, float]:
    config.model_name = normalize_model_name(config.model_name)
    device = get_device(config.device)
    output_dir = ensure_dir(Path(config.output_dir) / config.model_name / "test")
    test_loader, test_dataset = create_test_loader(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
    )

    checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=False)
    class_to_idx = checkpoint.get("class_to_idx", test_dataset.class_to_idx)
    validate_binary_classes(class_to_idx)

    model = get_model(
        model_name=config.model_name,
        num_outputs=1,
        pretrained=False,
        freeze_backbone=False,
        image_size=config.image_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = torch.nn.BCEWithLogitsLoss()
    test_loss, test_acc, test_auc, y_true, y_prob = evaluate(model, test_loader, criterion, device)
    y_pred = (y_prob >= config.threshold).astype(int)

    metrics = build_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        test_loss=test_loss,
        test_acc=test_acc,
        test_auc=test_auc,
        threshold=config.threshold,
    )
    save_json(metrics, output_dir / "test_metrics.json")
    plot_auroc(y_true, y_prob, output_dir / "auroc_curve.png", config.model_name)
    plot_confusion(y_true, y_pred, output_dir / "confusion_matrix.png", config.model_name)

    print(
        f"[{config.model_name}] test_loss={metrics['loss']:.4f} "
        f"test_acc={metrics['accuracy']:.4f} test_auc={metrics['auroc']:.4f}"
    )
    return metrics


def generate_gradcam_for_checkpoint(config: GradCAMConfig) -> Path:
    config.model_name = normalize_model_name(config.model_name)
    device = get_device(config.device)
    checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=False)
    class_to_idx = checkpoint.get("class_to_idx", {NEGATIVE_CLASS: 0, POSITIVE_CLASS: 1})
    validate_binary_classes(class_to_idx)

    model = get_model(
        model_name=config.model_name,
        num_outputs=1,
        pretrained=False,
        freeze_backbone=False,
        image_size=config.image_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    disable_inplace_modules(model)
    model.eval()

    target_layer = get_gradcam_target_layer(model, config.model_name)
    gradcam = GradCAM(
        model=model,
        target_layer=target_layer,
        reshape_transform=get_gradcam_reshape_transform(config.model_name),
    )
    transform = build_transforms(image_size=config.image_size, train=False)
    output_root = ensure_dir(Path(config.output_dir) / config.model_name / "gradcam")
    manifest_rows = []

    try:
        for split in config.splits:
            for image_path, class_name in iter_split_images(config.data_dir, split):
                probability, heatmap_path = predict_and_save_gradcam(
                    image_path=image_path,
                    true_class=class_name,
                    split=split,
                    gradcam=gradcam,
                    transform=transform,
                    output_root=output_root,
                    alpha=config.alpha,
                    threshold=config.threshold,
                    device=device,
                )
                manifest_rows.append(
                    {
                        "model": config.model_name,
                        "split": split,
                        "true_class": class_name,
                        "predicted_class": POSITIVE_CLASS if probability >= config.threshold else NEGATIVE_CLASS,
                        "pneumonia_probability": f"{probability:.6f}",
                        "source_path": str(image_path),
                        "heatmap_path": str(heatmap_path),
                    }
                )
    finally:
        gradcam.close()

    manifest_path = output_root / "gradcam_manifest.csv"
    save_manifest(manifest_rows, manifest_path)
    print(f"[{config.model_name}] saved {len(manifest_rows)} Grad-CAM heatmaps to {output_root}")
    return output_root


def disable_inplace_modules(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False


class GradCAM:
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        reshape_transform=None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer
        self.reshape_transform = reshape_transform
        self.activations = None
        self.gradients = None
        self.handles = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, _module, _inputs, output) -> None:
        self.activations = self._reshape(output.detach()).clone()

    def _save_gradients(self, _module, _grad_input, grad_output) -> None:
        self.gradients = self._reshape(grad_output[0].detach()).clone()

    def _reshape(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.reshape_transform is None:
            return tensor
        return self.reshape_transform(tensor)

    def __call__(self, input_tensor: torch.Tensor) -> Tuple[np.ndarray, float]:
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        logits = self.model(input_tensor).view(-1)
        pneumonia_logit = logits[0]
        pneumonia_probability = torch.sigmoid(pneumonia_logit.detach()).item()
        pneumonia_logit.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze()
        cam_min = cam.min()
        cam_max = cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam.cpu().numpy(), pneumonia_probability

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def iter_split_images(data_dir: Path, split: str) -> Iterable[Tuple[Path, str]]:
    split_dir = Path(data_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split not found: {split_dir}")

    for class_name in (NEGATIVE_CLASS, POSITIVE_CLASS):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                yield image_path, class_name


def predict_and_save_gradcam(
    image_path: Path,
    true_class: str,
    split: str,
    gradcam: GradCAM,
    transform: transforms.Compose,
    output_root: Path,
    alpha: float,
    threshold: float,
    device: torch.device,
) -> Tuple[float, Path]:
    original = Image.open(image_path).convert("RGB")
    input_tensor = transform(original).unsqueeze(0).to(device)
    heatmap, probability = gradcam(input_tensor)
    prediction = POSITIVE_CLASS if probability >= threshold else NEGATIVE_CLASS

    overlay = overlay_heatmap(original, heatmap, alpha=alpha)
    output_dir = ensure_dir(output_root / split / true_class)
    output_name = make_gradcam_filename(image_path, probability, prediction)
    output_path = output_dir / output_name
    overlay.save(output_path)
    return probability, output_path


def overlay_heatmap(original: Image.Image, heatmap: np.ndarray, alpha: float) -> Image.Image:
    heatmap_image = Image.fromarray((heatmap * 255.0).astype(np.uint8))
    heatmap_image = heatmap_image.resize(original.size, resample=Image.BILINEAR)
    heatmap_resized = np.asarray(heatmap_image).astype(np.float32) / 255.0

    base_array = np.asarray(original).astype(np.float32) / 255.0
    heatmap_rgb = plt.get_cmap("jet")(heatmap_resized)[..., :3].astype(np.float32)
    overlay = (1.0 - alpha) * base_array + alpha * heatmap_rgb
    overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


def make_gradcam_filename(image_path: Path, probability: float, prediction: str) -> str:
    probability_text = f"{probability:.4f}"
    return f"{image_path.stem}_pred-{prediction}_pneumonia-prob-{probability_text}.png"


def save_manifest(rows: List[Dict[str, str]], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fieldnames = [
        "model",
        "split",
        "true_class",
        "predicted_class",
        "pneumonia_probability",
        "source_path",
        "heatmap_path",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    test_loss: float,
    test_acc: float,
    test_auc: float,
    threshold: float,
) -> Dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else test_auc

    return {
        "loss": test_loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "accuracy_from_eval": test_acc,
        "auroc": auroc,
        "threshold": threshold,
        "classes": [NEGATIVE_CLASS, POSITIVE_CLASS],
        "precision": {
            NEGATIVE_CLASS: precision[0],
            POSITIVE_CLASS: precision[1],
        },
        "recall": {
            NEGATIVE_CLASS: recall[0],
            POSITIVE_CLASS: recall[1],
        },
        "f1": {
            NEGATIVE_CLASS: f1[0],
            POSITIVE_CLASS: f1[1],
        },
        "confusion_matrix": cm,
    }


def plot_auroc(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, name=model_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title(f"{model_name} test AUROC")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, model_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[NEGATIVE_CLASS, POSITIVE_CLASS],
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{model_name} confusion matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
