from model.model_id import ModelID
import torch
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights, EfficientNet_B0_Weights, \
    EfficientNet_B7_Weights, EfficientNet_B3_Weights, EfficientNet_B5_Weights
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

from model.feature_extraction import *
#from model.finetuning_lightning import ContrastiveFinetuner
#from model.finetuning_lightning import *

class ModelManager:

    @staticmethod
    def load_model(model_id: ModelID,
                   fine_tuning: bool,
                   pretrained_baselines_path: str = None,
                   path_fine_tuned_weights: str = None) -> FeatureExtractor:
        #if finetuned_model_path:
        #    if not os.path.exists(finetuned_model_path):
        #        raise FileNotFoundError("path to finetuned model not found")

        torch.set_grad_enabled(fine_tuning)

        #if path_fine_tuned_weights is not None:
            #fine_tuned_weights = torch.load(path_fine_tuned_weights,
            #                                weights_only=False,
            #                                )
            #model.load_state_dict(fine_tuned_weights)
            #model_L = ContrastiveFinetuner.load_from_checkpoint(path_fine_tuned_weights)

            # resets name to specific config
            #feature_extractor = model_L.feature_extractor
            #feature_extractor.name = path_fine_tuned_weights.split("/")[-1].replace(".ckpt", "")
            #feature_extractor.model_id = model_id

        #elif model_id == ModelID.RESNET18:
        if model_id == ModelID.RESNET18:
            model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
            model.fc = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.RESNET50:
            model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
            model.fc = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.EFFICIENT_NET_B0:
            model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
            model.classifier = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.EFFICIENT_NET_B3:
            model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
            model.classifier = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.EFFICIENT_NET_B4:
            model = models.efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT)
            model.classifier = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.EFFICIENT_NET_B5:
            model = models.efficientnet_b5(weights=EfficientNet_B5_Weights.DEFAULT)
            model.classifier = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.EFFICIENT_NET_B7:
            model = models.efficientnet_b7(weights=EfficientNet_B7_Weights.DEFAULT)
            model.classifier = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

        elif model_id == ModelID.ViT:
            #return VisualTransformerFeatureExtractor()
            feature_extractor = VisualTransformerFeatureExtractor()
        elif model_id == ModelID.CLIP_VISION:
            feature_extractor = CLIPVisionFeatureExtractor()
        elif model_id == ModelID.CLIP_TEXT:
            feature_extractor = CLIPTextFeatureExtractor()
        elif model_id == ModelID.DINO_V2_SMALL:
            feature_extractor = AutoImageFeatureExtractor(model_name="facebook/dinov2-small")
        elif model_id == ModelID.DINO_V2_BASE:
            feature_extractor = AutoImageFeatureExtractor(model_name="facebook/dinov2-base")
        elif model_id == ModelID.DINO_V3_SMALL:
            feature_extractor = AutoImageFeatureExtractor(model_name="facebook/dinov3-vits16-pretrain-lvd1689m")
        elif model_id == ModelID.DINO_V3_BASE:
            feature_extractor = AutoImageFeatureExtractor(model_name="facebook/dinov3-vitb16-pretrain-lvd1689m")
        elif model_id == ModelID.SWIN_T:
            #feature_extractor = AutoImageFeatureExtractor(model_name="microsoft/swin-tiny-patch4-window7-224")
            feature_extractor = AutoImageFeatureExtractor(model_name="microsoft/swinv2-tiny-patch4-window16-256")
        elif model_id == ModelID.SSCD:

            #model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
            #model.fc = torch.nn.Identity()

            model = torch.jit.load(
                f"{pretrained_baselines_path}/sscd_disc_mixup.torchscript.pt",
                map_location="cpu"
            ).eval()
            #model.fc = torch.nn.Identity()
            feature_extractor = FeatureExtractor(model)

            #state_dict = torch.load(
            #    f"{pretrained_baselines_path}/sscd_disc_mixup.torchscript.pt",
            #    map_location="cpu",
            #    weights_only=False,#Tue
            #)
            #feature_extractor.get_model().load_state_dict(state_dict)

        else:
            raise ValueError("Model not implemented")

        if path_fine_tuned_weights is not None:
            #weights = torch.load(path_fine_tuned_weights,
                                 #map_location="cpu",
            #                     weights_only=False)
            #model.load_state_dict(weights.state_dict())
            #model = torch.load(path_fine_tuned_weights)
            state_dict = torch.load(
                path_fine_tuned_weights,
                map_location="cpu",
                weights_only=True,
            )
            feature_extractor.get_model().load_state_dict(state_dict)

#            feature_extractor = FeatureExtractor(model)
            return feature_extractor
        else:

            feature_extractor.name = model_id.value
            feature_extractor.get_model().eval()

            return feature_extractor

