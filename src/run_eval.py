from evaluation.annotated_dataset_eval import AnnotatedDatasetEval
from model.model_id import ModelID
import argparse
from pathlib import Path
import json
import pandas as pd

"""
Used to run the retrieval evaluation from the command line

Example:
python run_eval.py --device cpu \\
                    --batch_size 16 \\
                    --annotations_file_name annotated_images_sample10_not_null.jsonl \\
                    --data_path ../working_data/media_retrieval

"""

def run_evaluation(device: str,
                   model_list: list[ModelID],
                   project_path: str,
                   images_df: pd.DataFrame,
                   baselines: bool,
                   batch_size_list:list[int]):
    """ Define which models will be used in the retrieval,
        the device (cpu/gpu) and where is the data

        Parameters:
            device: "cpu", "cuda:0" or "mps"
            data_path: folder containing scrapped data, annotations file
    """
    model_path = f"{project_path}/outputs/ft_models_pytorch_format"
    Path(model_path).mkdir(parents=True, exist_ok=True)
    annotated_eval = AnnotatedDatasetEval(storage_path=project_path,
                                          models_path=model_path)

    img_folder = f"{project_path}/inputs/imfact_dataset/images"
    result_df_path = f"{project_path}/outputs/results"
    Path(result_df_path).mkdir(parents=True, exist_ok=True)
    pretrained_baselines_path=f"{project_path}/inputs/pretrained_models"

    annotated_eval.evaluate_baselines(img_folder,
                                        images_df,
                                        result_df_path,
                                        pretrained_baselines_path,
                                        model_list,
                                        batch_size_list=batch_size_list,
                                        device=device)

if __name__ == '__main__':
    print("Starting evaluation")
    parser = argparse.ArgumentParser(description='run retrieval evaluation')
    parser.add_argument('--config_file', help='file with run/training configurations',
                        required=True)

    args = vars(parser.parse_args())
    config_file = args["config_file"]

    with open(config_file, "r", encoding="utf-8") as f:
        properties = json.load(f)

    print(properties)
    device = properties["device"]
    project_path = properties["project_path"]
    #annotations_file_name = properties["annotations_file_name"]
    #model_path = args["path_to_save_model"]
    experiment_id = "experiment_id"#properties["experiment_id"]
    baselines = bool(int(properties["baselines"]))

    images_df = pd.read_csv(f"{project_path}/inputs/imfact_dataset/imfact_img_urls.csv")

    model_list = [ModelID.RESNET50,
                  ModelID.EFFICIENT_NET_B4,
                  ModelID.ViT,
                  ModelID.CLIP_VISION,
                  #ModelID.DINO_V2_SMALL,
                  ModelID.DINO_V2_BASE,
                  ModelID.SWIN_T
                  ]
    #model_list = [ModelID.DINO_V2_LARGE,
    #              ModelID.DINO_V3_BASE]

    model_list = [ModelID.DINO_V3_BASE]
    print("Model list", model_list)

    run_evaluation(device,
                   model_list,
                   project_path,
                   images_df,
                   experiment_id,
                   baselines,
                   batch_size)
