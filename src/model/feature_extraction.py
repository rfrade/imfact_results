from abc import ABC, abstractmethod
import torch
import torchvision.models as models
from torchvision.models import ResNet18_Weights, ResNet50_Weights
import torchvision.transforms as transforms
import PIL
from PIL import Image
import numpy as np
from torchvision.transforms.transforms import Compose
from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, AutoModel
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer, CLIPVisionModel
from typing import List


def adjust_shape(tensor: torch.Tensor):
    """If the image is grey, like with shape [1, 200, 200], converts to RBG,
    like, [3, 200, 200]"""
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    return tensor


class FeatureExtractor(ABC):
    """
        Abstract class to work as a template for feature extraction.
        Encapsulates operations for different models, like forward,
        feature_extraction, loading fine-tuned models
    """

    def __init__(self,
                 model: torch.nn.Module,
                 preprocess_pipeline: Compose = None):
        self.model = model
        self.name = None

        if preprocess_pipeline is None:
            self.preprocess_pipeline = transforms.Compose([
                transforms.ToTensor(),
                transforms.CenterCrop(size=(224, 224)),
                transforms.Normalize(mean=torch.tensor([0.4850, 0.4560, 0.4060]),
                                     std=torch.tensor([0.2290, 0.2240, 0.2250]))
            ])
        else:
            self.preprocess_pipeline = preprocess_pipeline

    def set_model(self, model):
        self.model = model

    def get_model(self):
        return self.model

    def get_name(self):
        return self.name

    def preprocess(self, img: PIL.Image) -> torch.Tensor:
        return self.preprocess_pipeline(img)

    def to_device(self, device):
        self.model.to(device)

    def features_from_img_path(self, img_path: str) -> np.array:
        """
            returns the vector representation of the last layer of the model
            before classification
        """
        try:
            pil_image = Image.open(img_path)
            return self.features_from_pil(pil_image)
        except RuntimeError:
            print(f"error with image: {img_path}")
            raise

    def features_from_pil(self, pil_image: PIL.Image) -> np.array:
        """
            returns the vector representation of the last layer of the model
            before classification
        """
        try:
            normalized_tensor = self.preprocess_pipeline(pil_image.convert("RGB")).unsqueeze(0)
            return self.model(normalized_tensor)
        except RuntimeError:
            if pil_image.filename is not None:
                print(f"error with image: {pil_image.filename}")
            raise

    def features_from_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """also accept chunks. Remember that model and tensor
           need to be in the same device"""
        return self.model(tensor)

    def forward(self, tensor: torch.Tensor):
        """
        runs forward pass for fine-tuning
        """
        return self.model(tensor)


class TextFeatureExtractor(ABC):

    def __init__(self,
                 model,
                 tokenizer,
                 device):
        self.model = model.to(device)
        self.tokenizer = tokenizer

    def get_tokenizer(self):
        return self.tokenizer

    def get_model(self):
        return self.model

    @abstractmethod
    def tokenize(self, text_list: List[str]):
        pass

    @abstractmethod
    def get_text_features(self):
        pass


class Resnet50FeatureExtractor(FeatureExtractor):

    def __init__(self, fine_tuning):
        resnet50 = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        resnet50.fc = torch.nn.Identity()
        resnet50.eval()
        super().__init__(resnet50, fine_tuning)

class Resnet18FeatureExtractor(FeatureExtractor):

    def __init__(self):
        resnet18 = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        resnet18.fc = torch.nn.Identity()
        resnet18.eval()
        super().__init__(resnet18)


class CNNFineTunedFE(FeatureExtractor):

    def __init__(self,
                 pretrained_model: torch.nn.Module,
                 classifier_layer: torch.nn.Module,
                 path_finetuned_weights: str):
        classifier_layer = torch.nn.Identity()
        finetuned_weights = torch.load(path_finetuned_weights,
                                       weights_only=False,
                                       #map_location=torch.device('cpu')
                                       )
        pretrained_model.load_state_dict(finetuned_weights)
        pretrained_model.eval()
        super().__init__(pretrained_model)

class ResnetFineTunedFE(FeatureExtractor):

    def __init__(self,
                 pretrained_model: torch.nn.Module,
                 path_finetuned_weights: str):
        pretrained_model.fc = torch.nn.Identity()
        finetuned_weights = torch.load(path_finetuned_weights,
                                       weights_only=False,
                                       #map_location=torch.device('cpu')
                                       )
        pretrained_model.load_state_dict(finetuned_weights)
        pretrained_model.eval()
        super().__init__(pretrained_model)

class EfficientNetFineTunedFE(FeatureExtractor):

    def __init__(self,
                 pretrained_model: torch.nn.Module,
                 path_finetuned_weights: str):
        pretrained_model.classifier = torch.nn.Identity()
        finetuned_weights = torch.load(path_finetuned_weights,
                                       weights_only=False,
                                       #map_location=torch.device('cpu')
                                       )
        pretrained_model.load_state_dict(finetuned_weights)
        pretrained_model.eval()
        super().__init__(pretrained_model)


class EfficientNetFeatureExtractor(FeatureExtractor):

    def __init__(self, model):
        model.classifier = torch.nn.Identity()  #effnetb4.classifier[:-1]
        model.eval()
        super().__init__(model)

class VisualTransformerFeatureExtractor(FeatureExtractor):

    def __init__(self, vit_model=None):
        self.preprocessor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')
        if vit_model is None:
            self.model = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        else:
            self.model = vit_model
        super().__init__(self.model)

    def features_from_pil(self, pil_image: PIL.Image) -> np.array:
        """
            returns the vector representation of the last layer of the model
            before classification
        """
        try:
            inputs = self.preprocessor(images=pil_image,
                                       return_tensors="pt")
            model = self.get_model()
            outputs = model(**inputs)
            #return outputs.last_hidden_state.mean(dim=1)
            return outputs.pooler_output
        except RuntimeError:
            if pil_image.filename is not None:
                print(f"error with image: {pil_image.filename}")
            raise

    def preprocess(self, img: PIL.Image) -> torch.Tensor:
        tensor_dict = self.preprocessor(images=img, return_tensors="pt")
        tensor = tensor_dict["pixel_values"]
        # Shape from [1,1,3,224,224] to [3,224,224]
        return tensor.squeeze(1).squeeze(0)

    def features_from_tensor(self, tensor) -> torch.Tensor:
        """also accept chunks. Remember that model and tensor
           need to be in the same device"""
        # transformers expect a pixel value
        outputs = self.model(**{"pixel_values": tensor})
        #return outputs.last_hidden_state.mean(dim=1)
        return outputs.pooler_output

    def forward(self, tensor: torch.Tensor):
        return self.features_from_tensor(tensor)


class ViTFineTunedFE(VisualTransformerFeatureExtractor):
    def __init__(self,
                 path_finetuned_weights: str):
        self.vit_model = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')

        finetuned_weights = torch.load(path_finetuned_weights,
                                       weights_only=False,
                                       #map_location=torch.device('cpu')
                                       )
        self.vit_model.load_state_dict(finetuned_weights)
        self.vit_model.eval()
        super().__init__(self.vit_model)


class CLIPVisionFeatureExtractor(FeatureExtractor):

    def __init__(self):
        #model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        #self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        super().__init__(model)

    def preprocess(self, img: PIL.Image) -> torch.Tensor:
        tensor = self.processor(text=None,
                                         images=img,
                                         return_tensors="pt"
                                         )["pixel_values"]
        # Shape from [1,1,3,224,224] to [1, 3,224,224]
        return tensor.squeeze(1).squeeze(0)

    def features_from_pil(self, pil_image: PIL.Image) -> np.array:
        """
            returns the vector representation of the last layer of the model
            before classification
        """
        try:
            tensor = self.preprocess(img=pil_image)
            model = self.get_model()
            embedding = model.get_image_features(tensor)
            return embedding
        except RuntimeError:
            if pil_image.filename is not None:
                print(f"error with image: {pil_image.filename}")
            raise

    def features_from_tensor(self, tensor) -> torch.Tensor:
        """also accept chunks. Remember that model and tensor
           need to be in the same device"""
        # transformers expect a pixel value
        #return self.get_model().get_image_features(tensor)
        outputs = self.model(**{"pixel_values": tensor})
        return outputs.pooler_output#last_hidden_state.mean(dim=1)

    def forward(self, tensor: torch.Tensor):
        return self.features_from_tensor(tensor)


class CLIPTextFeatureExtractor(TextFeatureExtractor):

    def __init__(self, device="cpu"):
        model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        super().__init__(model, self.tokenizer, device)

    def tokenize(self, text_list: List[str]):
        return self.tokenizer(text_list, return_tensors="pt", padding='max_length')

    def get_text_features(self, tokenized_batch):
        return self.features_from_tensor(**tokenized_batch)


class AutoImageFeatureExtractor(FeatureExtractor):

    def __init__(self, model_name: str):
        # TODO: change name, feature_extractor is not a feature_extractor, it's a preprocessor
        self.preprocessor = AutoImageProcessor.from_pretrained(model_name)
        image_model = AutoModel.from_pretrained(model_name)

        super().__init__(image_model)

    def features_from_tensor(self, tensor) -> torch.Tensor:
        """
            returns the vector representation of the last layer of the model
            before classification
            Parameters:
                tensor: already preprocessed image
        """
        outputs = self.model(tensor)
        #return outputs.last_hidden_state.mean(dim=1)
        return outputs.pooler_output

    def forward(self, tensor: torch.Tensor):
        return self.features_from_tensor(tensor)

class AutoImageFTFeatureExtractor(FeatureExtractor):
    def __init__(self,
                 model_name: str,
                 path_finetuned_weights: str):
        self.model = AutoModel.from_pretrained(model_name)
        finetuned_weights = torch.load(path_finetuned_weights,
                                       weights_only=False,
                                       #map_location=torch.device('cpu')
                                       )
        self.model.load_state_dict(finetuned_weights)
        self.model.eval()
        super().__init__(self.model)

    def features_from_tensor(self, tensor) -> torch.Tensor:
        """
            returns the vector representation of the last layer of the model
            before classification
            Parameters:
                tensor: already preprocessed image
        """
        outputs = self.model(tensor)
        #return outputs.last_hidden_state.mean(dim=1)
        return outputs.pooler_output

class CLIPVisionFTFeatureExtractor(FeatureExtractor):

    def __init__(self, path_finetuned_weights):
        self.model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14")
        finetuned_weights = torch.load(path_finetuned_weights,
                                       weights_only=False,
                                       #map_location=torch.device('cpu')
                                       )
        self.model.load_state_dict(finetuned_weights)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        super().__init__(self.model)

    def preprocess(self, img: PIL.Image) -> torch.Tensor:
        tensor = self.processor(text=None,
                                images=img,
                                return_tensors="pt"
                                )["pixel_values"]
        # Shape from [1,1,3,224,224] to [1, 3,224,224]
        return tensor.squeeze(1).squeeze(0)

    def features_from_pil(self, pil_image: PIL.Image) -> np.array:
        """
            returns the vector representation of the last layer of the model
            before classification
        """
        try:
            tensor = self.preprocess(img=pil_image)
            model = self.get_model()
            embedding = model.get_image_features(tensor)
            return embedding
        except RuntimeError:
            if pil_image.filename is not None:
                print(f"error with image: {pil_image.filename}")
            raise

    def features_from_tensor(self, tensor) -> torch.Tensor:
        """also accept chunks. Remember that model and tensor
           need to be in the same device"""
        # transformers expect a pixel value
        #return self.get_model().get_image_features(tensor)
        outputs = self.model(**{"pixel_values": tensor})
        return outputs.pooler_output#last_hidden_state.mean(dim=1)

    def forward(self, tensor: torch.Tensor):
        return self.features_from_tensor(tensor)
        #return self.model(**{"pixel_values": tensor})

class SSCD_FeatureExtractor(Resnet50FeatureExtractor):


    def __init__(self, model, pretrained_baselines_path):

        super().__init__(model, preprocess_pipeline=None)
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        )
        skew_320 = transforms.Compose([
            transforms.Resize([320, 320]),
            transforms.ToTensor(),
            normalize,
        ])
        self.preprocess_pipeline = skew_320
        model_path = f"{pretrained_baselines_path}/sscd_disc_mixup.torchscript.pt"
        model = torch.jit.load(model_path)


