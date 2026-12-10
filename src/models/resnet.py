"""ResNet-18 transfer baseline, to separate architecture from ImageNet pre-training.

Resolution matters: ResNet-18 downsamples by 32x, so the stock stem gives a 1x1
final map at 32px and a 2x2 map at both 48px and 64px. 64px is used because it
keeps larger intermediate maps (4x4 vs 3x3 at layer3). Two honest options:

  input_size >= 64 with the stock stem   (default here -- keeps every pretrained
                                          weight, final map is 2x2)
  adapt_stem=True                        (3x3/stride-1 stem, no maxpool; better
                                          for small inputs but DISCARDS the
                                          pretrained conv1, which must be stated
                                          in the report)
"""
from __future__ import annotations

import torch.nn as nn

from ..common import LOG

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_resnet18(num_classes: int = 43, pretrained: bool = True,
                   adapt_stem: bool = False) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    # A failed weight download must not take the whole study down with it, but it
    # must also never be silent: a run that fell back to random init is NOT a
    # transfer-learning result, and the report would be wrong to call it one.
    weights_loaded = False
    model = None
    if pretrained:
        try:
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            weights_loaded = True
        except Exception as e:
            LOG.error(
                "could not download ImageNet weights (%s). Falling back to RANDOM "
                "initialisation. This run is NOT a transfer baseline -- do not report "
                "it as one. Fix the network, or pre-download the weights to "
                "~/.cache/torch/hub/checkpoints/, and re-run.", e,
            )
    if model is None:
        model = resnet18(weights=None)

    if adapt_stem:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    nn.init.normal_(model.fc.weight, 0, 0.01)
    nn.init.zeros_(model.fc.bias)
    model.gradcam_layer = model.layer4  # type: ignore[attr-defined]
    model.pretrained_weights_loaded = weights_loaded  # type: ignore[attr-defined]
    return model
