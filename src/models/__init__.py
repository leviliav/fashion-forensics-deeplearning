"""D4 multimodal fusion model package (PyTorch Lightning + W&B)."""

from src.models.fusion_net import FusionConfig, MultimodalFusionModule, MultimodalFusionNet
from src.models.survival import DEFAULT_SURVIVAL_BIN_EDGES

__all__ = [
    "DEFAULT_SURVIVAL_BIN_EDGES",
    "FusionConfig",
    "MultimodalFusionModule",
    "MultimodalFusionNet",
]
