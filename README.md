# ImFact: A dataset for near-duplicate retrieval of fact-checked images

Request access to dataset at: https://zenodo.org/records/24403846

ImFact is a multilingual dataset for near-duplicate image retrieval in automated fact-checking, comprising 1,911 images across 502 manually validated clusters and 29 languages. It captures naturally occurring image modifications and provides a benchmark for evaluating image retrieval methods in real-world misinformation scenarios.

To run the experiments:

1. Install the requirements.
2. Edit the location of the project in the config.json.
3. Download sscd_disc_mixup.torchscript.pt from https://github.com/facebookresearch/sscd-copy-detection
Inside the project directory, create the folder structure:

```
project_path/
├── inputs/
│   ├── imfact_dataset/
│   │   ├── imfact_zenodo.csv
│   │   ├── images # collected images here
│   ├──pretrained_models
│   │   ├── sscd_disc_mixup.torchscript.pt
├── outputs/ # results will be generated here
```

Then run:

```
python reproduce_results.py  --config_file=../config.json
```

The authors thank the funding from the Horizon Europe research and innovation programme under the Marie Skłodowska-Curie Grant Agreement No. 101073351. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.
