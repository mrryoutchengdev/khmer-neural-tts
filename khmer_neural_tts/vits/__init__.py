"""Pure PyTorch VITS (Variational Inference with adversarial learning for TTS) from scratch."""

from .model import VitsConfig, VitsModel
from .discriminator import MultiPeriodScaleDiscriminator

__all__ = ["VitsConfig", "VitsModel", "MultiPeriodScaleDiscriminator"]
