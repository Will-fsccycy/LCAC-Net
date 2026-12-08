import json
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
NEGATIVE_CLASS = "NORMAL"
POSITIVE_CLASS = "PNEUMONIA"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


PathLike = Union[Path, str]


def ensure_dir(path: PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_transforms(image_size: int = 512, train: bool = False) -> transforms.Compose:
    resize_size = int(round(image_size * 256 / 224))
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )

    if train:
        return transforms.Compose(
            [
                transforms.Resize((resize_size, resize_size)),
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


class PairedTrainTransform:
    def __init__(self, image_size: int = 512) -> None:
        self.image_size = image_size
        self.resize_size = int(round(image_size * 256 / 224))
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

    def __call__(self, image: Image.Image, guided_image: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        image = TF.resize(image, (self.resize_size, self.resize_size))
        guided_image = TF.resize(guided_image, (self.resize_size, self.resize_size))

        top, left, height, width = transforms.RandomResizedCrop.get_params(
            image,
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1),
        )
        image = TF.resized_crop(image, top, left, height, width, (self.image_size, self.image_size))
        guided_image = TF.resized_crop(
            guided_image,
            top,
            left,
            height,
            width,
            (self.image_size, self.image_size),
        )

        if random.random() < 0.5:
            image = TF.hflip(image)
            guided_image = TF.hflip(guided_image)

        angle = random.uniform(-10, 10)
        image = TF.rotate(image, angle)
        guided_image = TF.rotate(guided_image, angle)

        image, guided_image = self._apply_color_jitter(image, guided_image)
        image_tensor = TF.normalize(TF.to_tensor(image), self.mean, self.std)
        guided_tensor = TF.normalize(TF.to_tensor(guided_image), self.mean, self.std)
        return image_tensor, guided_tensor

    def _apply_color_jitter(
        self,
        image: Image.Image,
        guided_image: Image.Image,
    ) -> Tuple[Image.Image, Image.Image]:
        brightness = random.uniform(0.9, 1.1)
        contrast = random.uniform(0.9, 1.1)
        operations = ("brightness", "contrast")
        operations = random.sample(operations, k=len(operations))

        for operation in operations:
            if operation == "brightness":
                image = TF.adjust_brightness(image, brightness)
                guided_image = TF.adjust_brightness(guided_image, brightness)
            else:
                image = TF.adjust_contrast(image, contrast)
                guided_image = TF.adjust_contrast(guided_image, contrast)
        return image, guided_image


class RegionGuidedImageFolder(datasets.ImageFolder):
    def __getitem__(self, index: int):
        path, target = self.samples[index]
        image = self.loader(path)
        guided_image = create_region_guided_image(image)

        if self.transform is not None:
            image, guided_image = self.transform(image, guided_image)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, guided_image, target


def create_region_guided_image(image: Image.Image) -> Image.Image:
    guided_image = image.copy()
    width, height = guided_image.size
    side_width = max(1, width // 12)
    center_width = max(1, width // 10)
    center_left = max(0, (width - center_width) // 2)
    regions = (
        (0, side_width),
        (max(0, width - side_width), width),
        (center_left, min(width, center_left + center_width)),
    )

    for x0, x1 in regions:
        region_height = random.randint(max(1, height // 4), height)
        y0 = random.randint(0, height - region_height)
        box = (x0, y0, x1, y0 + region_height)
        patch = guided_image.crop(box)
        if random.random() < 0.5:
            patch = patch.filter(ImageFilter.GaussianBlur(radius=random.uniform(5.0, 15.0)))
        else:
            patch = add_noise_to_image(patch)
        guided_image.paste(patch, box)

    return guided_image


def add_noise_to_image(image: Image.Image, std: float = 25.0) -> Image.Image:
    array = np.asarray(image).astype(np.float32)
    noise = np.random.normal(loc=0.0, scale=std, size=array.shape)
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def create_image_folder(
    data_dir: PathLike,
    split: str,
    image_size: int,
    train: bool,
    contrastive: bool = False,
) -> datasets.ImageFolder:
    split_dir = Path(data_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split not found: {split_dir}")

    dataset_cls = RegionGuidedImageFolder if contrastive else datasets.ImageFolder
    transform = PairedTrainTransform(image_size=image_size) if contrastive else build_transforms(
        image_size=image_size,
        train=train,
    )
    dataset = dataset_cls(
        root=str(split_dir),
        transform=transform,
    )
    validate_binary_classes(dataset.class_to_idx)
    return dataset


def create_dataloaders(
    data_dir: PathLike,
    batch_size: int,
    image_size: int,
    num_workers: int,
    contrastive_train: bool = False,
) -> Tuple[Dict[str, DataLoader], Dict[str, datasets.ImageFolder]]:
    datasets_by_split = {
        "train": create_image_folder(
            data_dir,
            "train",
            image_size,
            train=True,
            contrastive=contrastive_train,
        ),
        "val": create_image_folder(data_dir, "val", image_size, train=False),
    }
    train_sampler = create_weighted_sampler(datasets_by_split["train"])
    dataloaders = {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=contrastive_train,
        ),
        "val": DataLoader(
            datasets_by_split["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    return dataloaders, datasets_by_split


def create_test_loader(
    data_dir: PathLike,
    batch_size: int,
    image_size: int,
    num_workers: int,
) -> Tuple[DataLoader, datasets.ImageFolder]:
    dataset = create_image_folder(data_dir, "test", image_size, train=False)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset


def validate_binary_classes(class_to_idx: Mapping[str, int]) -> None:
    expected = {NEGATIVE_CLASS, POSITIVE_CLASS}
    if set(class_to_idx) != expected:
        raise ValueError(f"Expected classes {sorted(expected)}, got {sorted(class_to_idx)}")
    if class_to_idx[NEGATIVE_CLASS] != 0 or class_to_idx[POSITIVE_CLASS] != 1:
        raise ValueError(
            f"Expected {NEGATIVE_CLASS}=0 and {POSITIVE_CLASS}=1, got {dict(class_to_idx)}"
        )


def class_counts(dataset: datasets.ImageFolder) -> Dict[str, int]:
    idx_to_class = {idx: class_name for class_name, idx in dataset.class_to_idx.items()}
    counts = {class_name: 0 for class_name in dataset.classes}
    for _, label in dataset.samples:
        counts[idx_to_class[label]] += 1
    return counts


def create_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    label_counts = [0 for _ in dataset.classes]
    for _, label in dataset.samples:
        label_counts[label] += 1

    if any(count == 0 for count in label_counts):
        counts_by_class = {class_name: label_counts[idx] for class_name, idx in dataset.class_to_idx.items()}
        raise ValueError(f"Cannot build weighted sampler with empty classes: {counts_by_class}")

    sample_weights = [1.0 / label_counts[label] for _, label in dataset.samples]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "max") -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"Expected mode to be 'min' or 'max', got {mode!r}")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float("inf") if mode == "min" else -float("inf")
        self.wait = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        improved = (
            score < self.best_score - self.min_delta
            if self.mode == "min"
            else score > self.best_score + self.min_delta
        )
        if improved:
            self.best_score = score
            self.wait = 0
            return True

        self.wait += 1
        if self.wait >= self.patience:
            self.should_stop = True
        return False


def save_json(data, path: PathLike) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, indent=2, ensure_ascii=False)


def to_jsonable(value):
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value
