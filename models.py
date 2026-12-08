import warnings
from collections import OrderedDict
from typing import Callable, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models.resnet import Bottleneck


ModelName = Literal[
    "densenet121",
    "resnet50",
    "cbam_resnet50",
    "cbam_densenet121",
    "vgg16",
    "mobilenet_v2",
    "vit_b_16",
    "efficientnet_b0",
]
SUPPORTED_MODELS = (
    "densenet121",
    "resnet50",
    "cbam_resnet50",
    "cbam_densenet121",
    "vgg16",
    "mobilenet_v2",
    "vit_b_16",
    "efficientnet_b0",
)
MODEL_ALIASES = {
    "cbam+resnet50": "cbam_resnet50",
    "cbam+densenet121": "cbam_densenet121",
    "mobilenetv2": "mobilenet_v2",
    "mobilenet-v2": "mobilenet_v2",
    "vit-b": "vit_b_16",
    "vit_b": "vit_b_16",
    "vit-b-16": "vit_b_16",
    "efficientnetb0": "efficientnet_b0",
    "efficientnet-b0": "efficientnet_b0",
}
SUPPORTED_MODEL_CHOICES = SUPPORTED_MODELS + tuple(MODEL_ALIASES) + (
    "CBAM+ResNet50",
    "CBAM+DenseNet121",
    "MobileNetV2",
    "ViT-B",
    "EfficientNet-B0",
)


def get_model(
    model_name: str,
    num_outputs: int = 1,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    image_size: int = 512,
) -> nn.Module:
    model_name = normalize_model_name(model_name)
    if model_name == "densenet121":
        return _build_densenet121(num_outputs, pretrained, freeze_backbone)
    if model_name == "resnet50":
        return _build_resnet50(num_outputs, pretrained, freeze_backbone)
    if model_name == "cbam_resnet50":
        return _build_cbam_resnet50(num_outputs, pretrained, freeze_backbone)
    if model_name == "cbam_densenet121":
        return _build_cbam_densenet121(num_outputs, pretrained, freeze_backbone)
    if model_name == "vgg16":
        return _build_vgg16(num_outputs, pretrained, freeze_backbone)
    if model_name == "mobilenet_v2":
        return _build_mobilenet_v2(num_outputs, pretrained, freeze_backbone)
    if model_name == "vit_b_16":
        return _build_vit_b_16(num_outputs, pretrained, freeze_backbone, image_size)
    if model_name == "efficientnet_b0":
        return _build_efficientnet_b0(num_outputs, pretrained, freeze_backbone)

    supported = ", ".join(SUPPORTED_MODEL_CHOICES)
    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {supported}")


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    model_name = normalize_model_name(model_name)
    if model_name == "densenet121":
        return model.features.denseblock4
    if model_name == "resnet50":
        return model.layer4
    if model_name == "cbam_resnet50":
        return model.layer4[-1]
    if model_name == "cbam_densenet121":
        return model.features.cbam4
    if model_name == "vgg16":
        return _last_conv2d(model.features)
    if model_name == "mobilenet_v2":
        return model.features[-1]
    if model_name == "vit_b_16":
        return model.encoder.layers[-1].ln_1
    if model_name == "efficientnet_b0":
        return model.features[-1]

    supported = ", ".join(SUPPORTED_MODEL_CHOICES)
    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {supported}")


def get_gradcam_reshape_transform(model_name: str) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    model_name = normalize_model_name(model_name)
    if model_name == "vit_b_16":
        return _reshape_vit_tokens_to_spatial
    return None


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(channels // reduction, 1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_attention = self.shared_mlp(self.avg_pool(x))
        max_attention = self.shared_mlp(self.max_pool(x))
        return self.sigmoid(avg_attention + max_attention)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_attention = torch.mean(x, dim=1, keepdim=True)
        max_attention, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_attention, max_attention], dim=1)
        return self.sigmoid(self.conv(attention))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class ProjectionHead(nn.Module):
    def __init__(self, in_features: int = 2048) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.layers(x), p=2, dim=1)


class BottleneckWithCBAM(nn.Module):
    expansion = Bottleneck.expansion

    def __init__(self, bottleneck: nn.Module) -> None:
        super().__init__()
        self.conv1 = bottleneck.conv1
        self.bn1 = bottleneck.bn1
        self.conv2 = bottleneck.conv2
        self.bn2 = bottleneck.bn2
        self.conv3 = bottleneck.conv3
        self.bn3 = bottleneck.bn3
        self.relu = bottleneck.relu
        self.downsample = bottleneck.downsample
        self.stride = bottleneck.stride
        self.cbam = CBAM(self.bn3.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.cbam(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class ResNetWithProjectionHead(nn.Module):
    def __init__(self, model: nn.Module, projection_in_features: int = 2048) -> None:
        super().__init__()
        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.avgpool = model.avgpool
        self.fc = model.fc
        self.projection_head = ProjectionHead(projection_in_features)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.fc(features)

    def forward_with_projection(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        return self.fc(features), self.projection_head(features)


def _build_densenet121(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _load_torchvision_model(
        builder=models.densenet121,
        weights_name="DenseNet121_Weights",
        pretrained=pretrained,
    )
    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_outputs)
    return model


def _build_cbam_densenet121(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _build_densenet121(num_outputs, pretrained, freeze_backbone)
    denseblock_channels = {
        "denseblock1": model.features.transition1.conv.in_channels,
        "denseblock2": model.features.transition2.conv.in_channels,
        "denseblock3": model.features.transition3.conv.in_channels,
        "denseblock4": model.classifier.in_features,
    }

    features = OrderedDict()
    for name, module in model.features.named_children():
        features[name] = module
        if name in denseblock_channels:
            block_number = name.replace("denseblock", "")
            features[f"cbam{block_number}"] = CBAM(denseblock_channels[name])
    model.features = nn.Sequential(features)
    return model


def _build_resnet50(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _load_torchvision_model(
        builder=models.resnet50,
        weights_name="ResNet50_Weights",
        pretrained=pretrained,
    )
    if freeze_backbone:
        for name, parameter in model.named_parameters():
            if not name.startswith("fc."):
                parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_outputs)
    return model


def _build_cbam_resnet50(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _build_resnet50(num_outputs, pretrained, freeze_backbone)
    _insert_cbam_into_resnet_bottlenecks(model)
    return ResNetWithProjectionHead(model, projection_in_features=model.fc.in_features)


def _build_vgg16(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _load_torchvision_model(
        builder=models.vgg16,
        weights_name="VGG16_Weights",
        pretrained=pretrained,
    )
    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_outputs)
    return model


def _build_mobilenet_v2(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _load_torchvision_model(
        builder=models.mobilenet_v2,
        weights_name="MobileNet_V2_Weights",
        pretrained=pretrained,
    )
    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_outputs)
    return model


def _build_vit_b_16(
    num_outputs: int,
    pretrained: bool,
    freeze_backbone: bool,
    image_size: int,
) -> nn.Module:
    if image_size % 16 != 0:
        raise ValueError(f"ViT-B/16 requires image_size divisible by 16, got {image_size}")

    model = _load_vit_b_16(pretrained=pretrained, image_size=image_size)
    if freeze_backbone:
        for name, parameter in model.named_parameters():
            if not name.startswith("heads."):
                parameter.requires_grad = False

    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_outputs)
    return model


def _build_efficientnet_b0(num_outputs: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = _load_torchvision_model(
        builder=models.efficientnet_b0,
        weights_name="EfficientNet_B0_Weights",
        pretrained=pretrained,
    )
    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_outputs)
    return model


def _insert_cbam_into_resnet_bottlenecks(model: nn.Module) -> None:
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        wrapped_blocks = OrderedDict(
            (block_name, BottleneckWithCBAM(block)) for block_name, block in layer.named_children()
        )
        setattr(model, layer_name, nn.Sequential(wrapped_blocks))


def _load_vit_b_16(pretrained: bool, image_size: int) -> nn.Module:
    model = models.vit_b_16(weights=None, image_size=image_size)
    if not pretrained:
        return model

    weights_enum = getattr(models, "ViT_B_16_Weights", None)
    if weights_enum is None:
        warnings.warn(
            "ViT_B_16_Weights is not available in this torchvision version. "
            "Falling back to random initialization.",
            RuntimeWarning,
        )
        return model

    try:
        state_dict = weights_enum.DEFAULT.get_state_dict(progress=True, check_hash=True)
        if image_size != 224:
            from torchvision.models.vision_transformer import interpolate_embeddings

            state_dict = interpolate_embeddings(
                image_size=image_size,
                patch_size=16,
                model_state=state_dict,
            )
        model.load_state_dict(state_dict)
    except Exception as exc:
        warnings.warn(
            f"Could not load pretrained weights for vit_b_16: {exc}. "
            "Falling back to random initialization.",
            RuntimeWarning,
        )
    return model


def _load_torchvision_model(builder, weights_name: str, pretrained: bool) -> nn.Module:
    if not pretrained:
        return _call_builder(builder, weights=None, pretrained=False)

    weights_enum = getattr(models, weights_name, None)
    if weights_enum is None:
        return _call_builder(builder, weights=None, pretrained=True)

    try:
        return builder(weights=weights_enum.DEFAULT)
    except Exception as exc:
        warnings.warn(
            f"Could not load pretrained weights for {builder.__name__}: {exc}. "
            "Falling back to random initialization.",
            RuntimeWarning,
        )
        return _call_builder(builder, weights=None, pretrained=False)


def _call_builder(builder, weights, pretrained: bool) -> nn.Module:
    try:
        return builder(weights=weights)
    except TypeError:
        return builder(pretrained=pretrained)


def _last_conv2d(module: nn.Module) -> nn.Conv2d:
    for child in reversed(list(module.modules())):
        if isinstance(child, nn.Conv2d):
            return child
    raise ValueError(f"No Conv2d layer found in {module.__class__.__name__}")


def _reshape_vit_tokens_to_spatial(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim != 3:
        raise ValueError(f"Expected ViT tokens with shape [B, N, C], got {tuple(tokens.shape)}")

    batch_size, _, channels = tokens.shape
    patch_tokens = tokens[:, 1:, :]
    grid_size = int(patch_tokens.size(1) ** 0.5)
    if grid_size * grid_size != patch_tokens.size(1):
        raise ValueError(
            f"Cannot reshape {patch_tokens.size(1)} ViT patch tokens into a square feature map."
        )
    return patch_tokens.reshape(batch_size, grid_size, grid_size, channels).permute(0, 3, 1, 2)


def normalize_model_name(model_name: str) -> str:
    normalized = model_name.lower()
    return MODEL_ALIASES.get(normalized, normalized)
