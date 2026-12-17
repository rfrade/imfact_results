import os

import jsonlines
import numpy as np
from typing import Dict, List
from tqdm import tqdm
import scipy
import pandas as pd

from evaluation.knn_search import HSNW_Search
from model.feature_extraction import FeatureExtractor
from model.model_manager import ModelManager
#from storage.dataset_id import DatasetID
from image.modification_id import ModificationID
from model.model_id import ModelID
#from storage.image_storage import ImageStorage
from storage.vector_storage import VectorStorage, _generate_embeddings
from evaluation.ranking_metrics import mean_average_precision, average_precision


def load_annotations_jsonl(annotations_file_path: str) -> Dict[str, str]:
    with jsonlines.open(annotations_file_path, 'r') as jsonl_f:
        jsondata = [obj for obj in jsonl_f]

    annotations = {}
    for line in jsondata:
        for k, v in line.items():
            annotations[k] = v
    return annotations

def col_to_retrieval_dictionary(df: pd.DataFrame,
                                query_col: str,
                                cluster_id_col: str,
                                filename_col: str):
    query_dict = {}

    for cluster_id, group in df.groupby(cluster_id_col):
        query_rows = group[group[query_col] == 1]

        # Should be exactly one query per cluster
        if len(query_rows) != 1:
            raise ValueError(
                f"Cluster {cluster_id} has {len(query_rows)} query images"
            )

        query_filename = query_rows[filename_col].iloc[0]

        # All other images in the cluster
        relevant_filenames = group.loc[
            group["query"] == 0, filename_col
        ].tolist()

        query_dict[query_filename] = relevant_filenames
    return query_dict

class AnnotatedDatasetEval:
    """
        evaluates retrieval of image/text of datasets for which there is an annotation json file
    """
    def __init__(self,
                 storage_path: str,
                 models_path: str = None):
        #storage_path = "../storage"
        #self.image_storage = ImageStorage(root_path=storage_path)
        self.vector_storage = VectorStorage(root_path=storage_path,
                                            image_storage=None)
        self.models_path = models_path
        self.name = None

    def evaluate(self,
                 img_folder: str,
                 images_df: pd.DataFrame,
                 result_df_path: str,
                 model_list: List[ModelID],
                 batch_size_list: list[int],
                 device: str):
        

        #annotations_dict = load_annotations_jsonl(annotations_file_path)
        annotations_dict = col_to_retrieval_dictionary(images_df,
                                                       query_col="query",
                                                       cluster_id_col="cluster_id",
                                                       filename_col="image_filename")


        try:
            result = self.get_results_dict()
            for model_id, batch_size in zip(model_list, batch_size_list):
                average_rp_list = []
                map5_list = []
                #model_dir = f"{self.models_path}/{model_id.value}"
                model_dir = f"{self.models_path}"

                #subfolders = [f for f in os.scandir(model_dir) if f.is_dir()]

                #result = self.get_results_dict()

                # every subfolder has a model with a different seed
                #for i in [1]:#range(1,6)
                for i in range(0,4):
                    #files = os.listdir(f"{model_dir}/{i}")
                    #checkpoint = [f for f in files if ".ckpt" in f][0]
                    #checkpoints = [f for f in files if ".pth" in f]
                    #for checkpoint in checkpoints:
                    print(f"starting model: {model_dir}")#- {i}
                    #ft_model_name = checkpoint.replace(".ckpt", "")
                    full_path = f"{model_dir}/{model_id.value}_{i}.pt"
                    feature_extractor = ModelManager.load_model(model_id,
                                                                path_fine_tuned_weights=full_path,
                                                                fine_tuning=False)

                    #checkpoint_name = checkpoint.replace(".ckpt", "")
                    #model_name = f"{model_id.value}/{subfolder}"
                    avg_r_precision, map5 = self.evaluate_model(annotations_dict,
                                                                batch_size,
                                                                device,
                                                                feature_extractor,
                                                                img_folder,
                                                                model_name=model_id.value)
                    average_rp_list.append(avg_r_precision)
                    map5_list.append(map5)

                    # compute mean and add to dict
                    self.add_to_result_dict(f"{model_id.value}_{i}",
                                            average_rp=np.round(np.mean(average_rp_list), 3),
                                            map5=np.round(np.mean(map5_list), 3),
                                            std_err_r=np.round(scipy.stats.sem(average_rp_list, ddof=1), 3),
                                            std_err_map5=np.round(scipy.stats.sem(map5_list, ddof=1), 3),
                                            result=result)

            df_result = pd.DataFrame(result)#.sort_values("model")
            df_result[["model", "average-r-precision", "map5"]].to_csv(f"{result_df_path}/finetuned.csv",
                             mode="w",
                             index=False)
            print(df_result)
        except Exception as e:
            raise e

    def add_to_result_dict(self,
                           model_name,
                           average_rp,
                           map5,
                           std_err_r,
                           std_err_map5,
                           result):
        result["model"].append(model_name)
        result["average-r-precision"].append(average_rp)
        result["map5"].append(map5)
        result["std_err_r"].append(std_err_r)
        result["std_err_map5"].append(std_err_map5)

    def evaluate_baselines(self,
                 img_folder: str,
                 images_df: pd.DataFrame,
                 result_df_path: str,
                 pretrained_baselines_path: str,
                 model_list: List[ModelID],
                 batch_size_list: list[int],
                 device: str):

        #annotations_dict = load_annotations_jsonl(annotations_file_path)
        annotations_dict = col_to_retrieval_dictionary(images_df,
                                                       query_col="query",
                                                       cluster_id_col="cluster_id",
                                                       filename_col="image_filename")

        try:
            result = self.get_results_dict()
            for model_id, batch_size in zip(model_list, batch_size_list):

                feature_extractor = ModelManager.load_model(model_id,
                                                            pretrained_baselines_path=pretrained_baselines_path,
                                                            fine_tuning=False)

                model_name = f"{model_id.value}"
                average_rp, map5 = self.evaluate_model(annotations_dict,
                                                       batch_size,
                                                       device,
                                                       feature_extractor,
                                                       img_folder,
                                                       model_name)

                self.add_to_result_dict(model_name,
                                       average_rp,
                                       map5,
                                       std_err_r=0,
                                       std_err_map5=0,
                                       result=result)

            df_result = pd.DataFrame(result)#.sort_values("model")
            print(df_result)
            df_result.to_csv(f"{result_df_path}/baselines.csv",
                             mode="w",
                             index=False)
        except Exception as e:
            raise e

    def get_results_dict(self):
        return {"model": [],
                "average-r-precision": [],
                "map5": [],
                "std_err_r": [],
                "std_err_map5": []
                }

    def evaluate_model(self,
                       annotations_dict,
                       batch_size,
                       device,
                       feature_extractor,
                       img_folder,
                       model_name: str):
        query_vecs, retrieval_vecs, expected_vectors_dic = self.create_expected_vectors_from_ft(
            img_folder,
            annotations_dict,
            feature_extractor,
            batch_size,
            device)
        # transform vectors into binary relevance indicators [0,1,0...]

        return self.evaluate_retrieval(query_vecs,
                                       retrieval_vecs,
                                       expected_vectors_dic,
                                       model_name
                                       )


    def create_expected_vectors_from_ft(self,
                                        query_img_folder: List[str],
                                        annotations_dict: Dict[str, List[str]],
                                        feature_extractor: FeatureExtractor,
                                        batch_size=10,
                                        device="cpu",
                                        ):
        #query_retrieval_filenames, query_retrieval_vectors = self.vector_storage.load_embeddings(dataset_id,
        #                                                                                         model_id)
        query_retrieval_filenames, query_retrieval_vectors = self.gen_embeddings_from_finetuned(
                                                                                  query_img_folder,
                                                                                  annotations_dict,
                                                                                  feature_extractor,
                                                                                  batch_size=batch_size,
                                                                                  device=device)

        query_vecs = np.empty([])
        retrieval_vecs = np.empty([])

        qr_filenames_no_path = [f.split("/")[-1] for f in query_retrieval_filenames]

        # stores image file name and the indices of the expected vectors
        expected_vectors_dic = {}
        query_list = []
        retrieval_list = []
        i = 0  # retrieval indices
        j = 0  # query indices

        for query_img, retrieval_imgs in annotations_dict.items():
            if len(retrieval_imgs) == 0:
                continue
            #elif len(retrieval_imgs) > 10:
            #    continue

            expected_indices = []
            index_query_vec = qr_filenames_no_path.index(query_img)
            query_list.append(query_retrieval_vectors[index_query_vec])
            for img in retrieval_imgs:
                index = qr_filenames_no_path.index(img)
                expected_indices.append(i)
                retrieval_list.append(query_retrieval_vectors[index])
                i += 1
            expected_vectors_dic[j] = expected_indices
            j += 1

        # retrieval_vecs will be used to build the search index
        retrieval_vecs = np.array(retrieval_list)
        query_vecs = np.array(query_list)

        return query_vecs, retrieval_vecs, expected_vectors_dic


    def create_expected_vectors_dic(self, dataset_id, model_id, annotations_dict):
        """ TODO: comment"""
        query_retrieval_filenames, query_retrieval_vectors = self.vector_storage.load_embeddings(dataset_id,
                                                                                                 model_id)

        query_vecs = np.empty([])
        retrieval_vecs = np.empty([])

        qr_filenames_no_path = [f.split("/")[-1] for f in query_retrieval_filenames]

        # stores image file name and the indices of the expected vectors
        expected_vectors_dic = {}
        query_list = []
        retrieval_list = []
        i = 0  # retrieval indices
        j = 0  # query indices
        for query_img, retrieval_imgs in annotations_dict.items():
            if len(retrieval_imgs) == 0:
                continue
            #elif len(retrieval_imgs) > 10:
            #    continue

            expected_indices = []
            index_query_vec = qr_filenames_no_path.index(query_img)
            query_list.append(query_retrieval_vectors[index_query_vec])
            for img in retrieval_imgs:
                index = qr_filenames_no_path.index(img)
                expected_indices.append(i)
                retrieval_list.append(query_retrieval_vectors[index])
                i += 1
            expected_vectors_dic[j] = expected_indices
            j += 1

        # retrieval_vecs will be used to build the search index
        retrieval_vecs = np.array(retrieval_list)
        query_vecs = np.array(query_list)

        return query_vecs, retrieval_vecs, expected_vectors_dic

    def evaluate_retrieval(self,
                           query_vecs: np.ndarray,
                           retrieval_vecs: np.ndarray,
                           expected_vectors_dic: Dict[int, List[int]],
                           model_name: str,
                           #result_dict: Dict[str, List[float]]
                           ):
        """ add metrics to result_dict """

        hnsw = HSNW_Search(retrieval_vecs)
        precision_list = []
        hits1_list = []
        hit5_list = []

        items = expected_vectors_dic.items()
        for index_for_query, expected_indices in tqdm(items, total=len(items)):
            # k is different for every query
            k = len(expected_indices)

            query_vec = query_vecs[index_for_query]
            #labels, distances = hnsw.knn_query(query_vec, k)
            top10, distances = hnsw.knn_query(query_vec, 10)
            labels = [top10[0][0:k]]
            #intersection = np.intersect1d(expected_indices, labels[0])
            #precision_list.append(len(intersection) / k)

            relevant_results = np.isin(expected_indices, labels[0]).astype(int)
            #p_at_k = precision_at_k(relevant_results, k)
            avg_precision = average_precision(relevant_results)
            precision_list.append(avg_precision)

            #hits1_list.append([int(top10[0][0] in expected_indices)])
            hits_5 = np.isin(top10[0][0:5], expected_indices).astype(int)
            assert len(hits_5) == 5
            hit5_list.append(hits_5)

        avg_r_precision = np.round(np.mean(precision_list), 3)
        #s_err_r = scipy.stats.sem(precision_list, ddof=1)

        #map1 =mean_average_precision(hits1_list)
        #s_err_1 = np.round(scipy.stats.sem(hits1_list, ddof=1), 3)[0]
        avg_precision_5 = [average_precision(r) for r in hit5_list]
        map5 = np.round(np.mean(avg_precision_5), 3)
        #avg_p = [average_precision(r) for r in map5_list]
        #s_err_5 = np.round(scipy.stats.sem(avg_precision_5, ddof=1), 3)

        #result_dict["model"].append(model_name)
        #result_dict["average-r-precision"].append(np.round(avg_r_precision, 3))
        #result_dict["map1"].append(np.round(map1, 3))
        #result_dict["map5"].append(np.round(map5, 3))
        #result_dict["std_err_r"].append(np.round(s_err_r, 3))
        #result_dict["std_err_map1"].append(np.round(s_err_1, 3))
        #result_dict["std_err_map5"].append(np.round(s_err_5, 3))

        print(f"{model_name}, AVR RP: {avg_r_precision}, MAP_5:{map5}")
        return avg_r_precision, map5

    def gen_embeddings_from_finetuned(self,
                                      img_folder: str,
                                      annotations_dict: Dict[str, List[str]],
                                      feature_extractor: FeatureExtractor,
                                      batch_size=10,
                                      device="cpu"):

        query_img_list = []
        retrieval_img_list = []
        for query_img, retrieval_imgs in annotations_dict.items():
            query_img_list.append(f"{img_folder}/{query_img}")
            for retrieval_img in retrieval_imgs:
                retrieval_img_list.append(f"{img_folder}/{retrieval_img}")

        imgs_to_generate_embeddings = query_img_list + retrieval_img_list
        vectors = _generate_embeddings(batch_size=128,
                                        device=device,
                                        feature_extractor=feature_extractor,
                                        filenames=imgs_to_generate_embeddings)
        return imgs_to_generate_embeddings, vectors
