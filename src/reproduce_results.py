"""
    Runs the whole pipeline.

    If a step is identified to be already done, skip
    to the next
"""
import argparse
import json
import torch
import random
import numpy as np
import pandas as pd
from run_eval import run_evaluation
from model.model_id import ModelID

#from image.agumentations_test_set import create_augmentations_test_set

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

if __name__ == "__main__":
    print("Starting evaluation")
    parser = argparse.ArgumentParser(description='run retrieval evaluation')
    parser.add_argument('--config_file', help='file with run/training configurations',
                        required=True)

    args = vars(parser.parse_args())
    config_file = args["config_file"]

    with open(config_file, "r", encoding="utf-8") as f:
        properties = json.load(f)

    print(properties)
    environment = properties["environment"]
    project_path = properties["project_path"]
    #batch_size = int(properties["batch_size"])
    device = properties["device"]
    images_df = pd.read_csv(f"{project_path}/inputs/imfact_dataset/imfact_zenodo.csv")

    model_config_list: list[dict] = properties["model_list"]

    model_list = []
    eval_batch_size_list = []
    for model_config in model_config_list:
        if model_config["run"] == False:
            continue

        # model_config is a dictionary
        model = ModelID.load_from_name(model_config["name"])
        model_list.append(model)

        eval_batch_size_list.append(int(model_config["eval_bs"]))

    if environment == "local":
        sampled_groups = (
        images_df["cluster_id"]
            .drop_duplicates()
            .sample(frac=0.10, random_state=0)
        )
        images_df = images_df[images_df["cluster_id"].isin(sampled_groups)]

    # STEP 0: set seed
    set_seed(0)

    run_evaluation(device,
                model_list,
                project_path,
                images_df,
                baselines=True,
                batch_size_list=eval_batch_size_list)

    print(f"results generated to {project_path}/outputs")

    # STEP 5: evaluate baselines on other datasets


    # STEP 6: evaluate fine-tuned models on other datasets

    # evaluate models on mocheg
    # evaluate mocheg retrieval on imfact
    # evaluate models on M3-check
    # evaluate M3-check model on imfact

