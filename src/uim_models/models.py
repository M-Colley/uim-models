"""
Importance model (UMSI) and multi-duration model (MD-SEM) with a pretrained encoder.

UMSI: Fosco et al. (UIST 2020), arXiv 2008.02912, "Model architecture".
MD-SEM: Fosco et al. (CVPR 2020), "How much time do you have?", Section 5 and
supplement Tables 1 and 2.

Deviations from both papers:
- Encoder: DINOv2 ViT-S/14 with registers (384 channels, stride 14) replaces
  Xception. It is frozen by default. ResNet-50 is a comparison for research.
- The output is a softmax over the valid pixels, upsampled bilinearly to the
  input size. The papers name no output activation.

Deviations from UMSI:
- ASPP is torchvision's: atrous convolutions are not depthwise separable, and it
  has batch normalization. Its image pooling branch is removed, which leaves the
  four convolutions of the paper (1x1 for rate 1; rates 6, 12, 18).
- Four classes (UEyes categories) instead of six.
- Dropout of 0.3 follows the ASPP projection, the dense layer of the branch, and
  each decoder block. The paper applies it to "all layers".
- The paper gives no filter counts for the classification branch and the
  decoder. They are 256 for the branch and 256, 128, 64 for the decoder.

Deviations from MD-SEM:
- The dense layer of the temporal module maps 384 to 512 units, so it does not
  reduce the dimensionality as it does from 2048.
- The decoder ends in one channel, as Section 5.5 states. Table 2 lists 3.
- ReLU follows each decoder convolution. Table 2 lists no activation.
"""

from typing import Any

import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.models.segmentation.deeplabv3 import ASPP

DINOV2 = "vit_small_patch14_reg4_dinov2.lvd142m"
REVISION = "c04b5193082a8d5b0c4856c7937384a48136c5de"  # of timm/<DINOV2> on Hugging Face
DROPOUT = 0.3


class Encoder(nn.Module):
    """
    Feature maps of an image in [0, 1].

    `train_blocks` unfreezes the last n transformer blocks (DINOv2) or
    bottleneck blocks (ResNet-50). Frozen parts stay in evaluation mode.
    """

    channels: int
    backbone: Any
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, name: str = "dinov2", train_blocks: int = 0, pretrained: bool = True):
        super().__init__()
        self.name = name
        if name == "dinov2":
            vit: Any = timm.create_model(
                DINOV2,
                pretrained=pretrained,
                pretrained_cfg_overlay={"hf_hub_id": f"timm/{DINOV2}@{REVISION}"},
                dynamic_img_size=True,
            )
            self.backbone = vit
            self.channels = vit.num_features
            blocks = list(vit.blocks)
            last = [vit.norm]
        elif name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            # Output stride 8: the UMSI paper also removes the last two strides.
            self.backbone = resnet50(
                weights=weights, replace_stride_with_dilation=[False, True, True]
            )
            del self.backbone.avgpool, self.backbone.fc
            self.channels = 2048
            b = self.backbone
            blocks = [*b.layer1, *b.layer2, *b.layer3, *b.layer4]
            last = []
            # Marks state dicts that `export.py` refuses (ImageNet terms).
            self.register_buffer("research_only", torch.tensor(True))
        else:
            raise ValueError(f"unknown encoder {name!r}")
        self.backbone.requires_grad_(False)
        self.trainable = blocks[-train_blocks:] + last if train_blocks else []
        for module in self.trainable:
            module.requires_grad_(True)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), False)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        for module in self.trainable:
            module.train(mode)
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        # On a GPU, bfloat16 halves the time of the encoder.
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
            return self._features(x).float()

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if self.name == "dinov2":
            return self.backbone.forward_intermediates(
                x, indices=1, norm=True, intermediates_only=True
            )[0]
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        return b.layer4(b.layer3(b.layer2(b.layer1(x))))


def _conv(in_channels: int, out_channels: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, padding=dilation, dilation=dilation),
        nn.ReLU(),
    )


def _decoder(in_channels: int, convs: tuple[int, int, int], dilation: int) -> nn.Sequential:
    """Three blocks of convolutions, 2x upsampling, and dropout, then a 1x1 convolution."""
    layers: list[nn.Module] = []
    for count, out_channels in zip(convs, (256, 128, 64), strict=True):
        for _ in range(count):
            layers.append(_conv(in_channels, out_channels, dilation=dilation))
            in_channels = out_channels
        layers += [nn.Upsample(scale_factor=2, mode="bilinear"), nn.Dropout(DROPOUT)]
    return nn.Sequential(*layers, nn.Conv2d(in_channels, 1, 1))


def to_density(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Upsample `(B, C, h, w)` logits to the mask and apply a softmax over its valid pixels."""
    logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear")
    logits = logits.masked_fill(~mask, -torch.inf)
    return logits.flatten(2).softmax(-1).view_as(logits)


class ImportanceModel(nn.Module):
    """UMSI. Returns the density `(B, 1, H, W)` and the class probabilities `(B, 4)`."""

    def __init__(self, encoder: Encoder, classes: int = 4):
        super().__init__()
        self.encoder = encoder
        c = encoder.channels
        self.aspp = ASPP(c, [6, 12, 18])
        self.aspp.convs = self.aspp.convs[:4]  # drop image pooling
        self.aspp.project[0] = nn.Conv2d(4 * 256, 256, 1, bias=False)
        self.aspp.project[-1] = nn.Dropout(DROPOUT)
        self.branch = nn.Sequential(
            _conv(c, 256),
            _conv(256, 256),
            _conv(256, 256, stride=3),
            _conv(256, 256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )
        self.classifier = nn.Linear(256, classes)
        self.decoder = _decoder(512, (2, 2, 1), dilation=1)

    def forward(self, image: torch.Tensor, mask: torch.Tensor):
        features = self.encoder(image)
        code = self.branch(features)
        pyramid = self.aspp(features)
        joined = torch.cat([pyramid, code[..., None, None].expand_as(pyramid)], dim=1)
        return to_density(self.decoder(joined), mask), self.classifier(code).softmax(-1)


class TemporalExcitation(nn.Module):
    """MD-SEM Section 5.3: an LSTM rescales the channels once per duration."""

    def __init__(self, channels: int, durations: int = 3, hidden: int = 512):
        super().__init__()
        self.durations = durations
        self.reduce = nn.Linear(channels, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(B, C, h, w)` to `(B, T, C, h, w)`."""
        pooled = self.reduce(features.mean((2, 3)))
        states, _ = self.lstm(pooled[:, None].expand(-1, self.durations, -1))
        scale = self.expand(states.relu()).sigmoid()
        return features[:, None] * scale[..., None, None]


class MultiDurationModel(nn.Module):
    """MD-SEM. Returns densities `(B, T, H, W)` for 1 s, 3 s, and 7 s, and `None`."""

    def __init__(self, encoder: Encoder, durations: int = 3):
        super().__init__()
        self.encoder = encoder
        self.temporal = TemporalExcitation(encoder.channels, durations)
        self.decoder = _decoder(encoder.channels, (2, 2, 2), dilation=2)

    def forward(self, image: torch.Tensor, mask: torch.Tensor):
        scaled = self.temporal(self.encoder(image))
        b, t = scaled.shape[:2]
        logits = self.decoder(scaled.flatten(0, 1))
        return to_density(logits.view(b, t, *logits.shape[-2:]), mask), None
