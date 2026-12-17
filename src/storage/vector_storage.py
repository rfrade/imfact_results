import pickle
from storage import storage_utils
from image import modification_id
from more_itertools import chunked

import numpy as np
import os
from typing import List, Tuple
from tqdm import tqdm

from image.modification_id import ModificationID
#from storage.dataset_id import DatasetID
from model.feature_extraction import FeatureExtractor
from model.model_manager import ModelManager
from model.model_id import ModelID
#from storage.image_storage import ImageStorage
from PIL import Image
import torch

#def generate_embeddings(filenames, model_id) -> np.array:
#    tensor_list = []
#    for img_path in tqdm(filenames):
#        feature_extractor = ModelManager.load_model(model_id)
#        feature_tensor = feature_extractor.features_from_img_path(img_path)
#        tensor_list.append(feature_tensor)
#    return np.stack(tensor_list)


def get_n_batches(n, batch_size):
    if n < batch_size:
        return 1

    last = n % batch_size
    n_batches = (n - last) / batch_size
    n_batches = n_batches + 1
    return int(n_batches)


def generate_image_embeddings(filenames: List[str],
                              model_id: ModelID,
                              batch_size: int = 128,
                              device: str = "cpu") -> np.array:
    """ generates image embeddings """
    feature_extractor = ModelManager.load_model(model_id)
    return _generate_embeddings(batch_size, device, feature_extractor, filenames)


def _generate_embeddings(batch_size, device, feature_extractor, filenames):
    preprocessed_list = []
    for img_path in tqdm(filenames):
        img = Image.open(img_path).convert("RGB")
        preprocessed_img = feature_extractor.preprocess(img)
        preprocessed_list.append(preprocessed_img)
    preprocessed_tensors = torch.stack(preprocessed_list)
    return batch_process(preprocessed_tensors,
                         batch_size,
                         feature_extractor,
                         device)


def batch_process(preprocessed_tensors: torch.Tensor,
                  batch_size: int,
                  feature_extractor: FeatureExtractor,
                  device: str) -> np.array:
    feature_extractor.to_device(device)
    preprocessed_tensors = preprocessed_tensors.to(device)
    n_batches = get_n_batches(n=len(preprocessed_tensors), batch_size=batch_size)
    chunks = preprocessed_tensors.chunk(n_batches)

    result_list = []
    print("starting chunks")
    for chunk in tqdm(chunks):
        feature_chunk = feature_extractor.features_from_tensor(chunk)
        result_list.append(feature_chunk)
    if device != "cpu":
        return torch.vstack(result_list).detach().cpu().numpy()
    else:
        return torch.vstack(result_list).numpy()


class VectorStorage:
    """
        Interface to manage access to embeddings.
        Saves embeddings in the following structure:
        /{self.embeddings_path}/{dataset_id}/{model_id}_{modification_id}_embedding.pickle
    """
    def __init__(self, root_path: str,
                 image_storage = None):
        """
            @param embeddings_path: path where embeddings will be saved
        """

        #if image_storage is None:
        #    self.image_storage = ImageStorage(root_path)
        #else:
        #    self.image_storage = image_storage

        self.embeddings_path = f"{root_path}/embeddings"

        storage_utils.create_dir(self.embeddings_path)

    def _create_embeddings_file(self,
                               data: np.ndarray,
                               filename: str):
        if os.path.exists(filename):
            os.remove(filename)

        with open(filename, 'wb') as handle:
            pickle.dump(data, handle)
            print(f"saved embeddings to {filename}")


    def _embeddings_to_storage(self, dataset_id,
                               model_id: ModelID,
                               modification_list: List[ModificationID],
                               data: np.ndarray):
        """ save data into storage system. Right now it is saved to a pickle file in the filesystem,
            in the future it might change to hd5 / vector databases
        """
        pickle_path = self._get_full_pickle_path(dataset_id, model_id, modification_list)
        self._create_embeddings_file(filename=pickle_path,
                                     data=data)

    def _load_embeddings_data(self, filename: str) -> np.ndarray:
        with open(filename, 'rb') as handle:
            embeddings_data = pickle.load(handle)
        return embeddings_data

    def _embeddings_from_storage(self,
                                 dataset_id,
                                 model_id: ModelID,
                                 modification_list: List[ModificationID]) -> Tuple[List[str], np.ndarray]:
        pickle_path = self._get_full_pickle_path(dataset_id, model_id, modification_list)
        with open(pickle_path, 'rb') as handle:
            embeddings = pickle.load(handle)
        filenames = self.load_filenames(dataset_id, modification_list)

        return filenames, embeddings

    def _get_full_pickle_path(self,
                              dataset_id,
                              model_id: ModelID,
                              modification_list: List[ModificationID]) -> str:
        dataset_folder = self.get_embeddings_dataset_folder(dataset_id)
        filename = self.get_embedding_file_name(model_id, modification_list)
        return f"{dataset_folder}/{filename}"

    def list_registered_datasets(self) -> List[str]:
        folder_files = os.listdir(self.embeddings_path)
        dataset_files = [f.replace(".pickle", "") for f in folder_files if "pickle" in f]
        #return dataset_files
        raise NotImplementedError

    def get_embedding_file_name(self,
                                model_id: ModelID,
                                modification_list: List[ModificationID]) -> str:
        modifications_sufix = modification_id.modifications_name_concatenated(modification_list)
        filename = f"{model_id.value}_{modifications_sufix}_embeddings.pickle"
        return filename

    def get_embeddings_dataset_folder(self, dataset_id):
        return f"{self.embeddings_path}/{dataset_id.value}"


    def dataset_already_exists(self,
                               dataset_id,
                               model_id: ModelID,
                               modification_list: List[ModificationID]) -> bool:
        """ returns True if the embeddings were already extracted """
        picle_path = self._get_full_pickle_path(dataset_id, model_id, modification_list)
        return os.path.exists(picle_path)

    def load_embeddings(self, dataset_id,
                        model_id: ModelID,
                        modification_list: List[ModificationID] = None) -> Tuple[List[str], np.ndarray]:
        """
            @returns lista c
        """
        if modification_list is None:
            modification_list = [ModificationID.ORIGINAL]

        if not self.dataset_already_exists(dataset_id, model_id, modification_list):
            path = self.get_embeddings_dataset_folder(dataset_id)
            raise Exception(f"Vectors for {path} don't exists")

        return self._embeddings_from_storage(dataset_id, model_id, modification_list)

    #def load_filenames(self,
    #                   dataset_id,
    #                   modification_list: List[ModificationID]) -> List[str]:
    #    return self.image_storage.load_dataset_image_paths(dataset_id,
    #                                                       modification_list)
