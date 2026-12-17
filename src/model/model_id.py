from enum import Enum


class ModelID(Enum):
    """Enum with model names"""
    RESNET50 = "resnet50"
    RESNET18 = "resnet18"
    EFFICIENT_NET_B0 = "efficient_net_b0"
    EFFICIENT_NET_B3 = "efficient_net_b3"
    EFFICIENT_NET_B4 = "efficient_net_b4"
    EFFICIENT_NET_B5 = "efficient_net_b5"
    EFFICIENT_NET_B7 = "efficient_net_b7"
    ViT = "vision_transformer"
    CLIP_VISION = "clip_image"
    CLIP_TEXT = "clip_text"
    DINO_V2_SMALL = "dinoV2small"
    DINO_V2_BASE = "dinoV2base"
    DINO_V2_LARGE = "dinoV2large"
    DINO_V3_SMALL = "dinoV3small"
    DINO_V3_BASE = "dinoV3base"
    SWIN_T = "swin_t"
    SSCD = "sscd"

    @staticmethod
    def load_from_name(name: str):
        for model in ModelID:
            if model.value == name:
                return model
        return None
