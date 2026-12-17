from model.model_id import ModelID
from pytorch_metric_learning import losses, miners

class ExperimentConfig:

    def __init__(self,
                 model_id: ModelID,
                 project_path: str,
                 batch_size: int,
                 device: str,
                 learning_rate: float,
                 seed: int,
                 loss_function: losses.BaseMetricLossFunction,
                 loss_name: str,
                 negative_type: str,
                 total_negatives: int,
                 miner: miners.BaseMiner = None,
                 sample: float = 1):
        self.model_id=model_id
        self.project_path=project_path
        self.batch_size=batch_size
        self.device=device
        self.learning_rate = learning_rate
        self.seed=seed
        self.loss_function = loss_function
        self.loss_name = loss_name
        self.miner = miner
        self.negative_type = negative_type
        self.sample = sample
        self.total_negatives = total_negatives

    def log(self):
        #print(f"{self.loss_name} - {self.negative_type} - {self.total_negatives}")
        print(f"{self.loss_name} - {self.learning_rate}")