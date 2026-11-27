# Registers all EvalArena database models.

from evalarena.database.models.model import Model
from evalarena.database.models.model_version import ModelVersion
from evalarena.database.models.dataset import Dataset
from evalarena.database.models.dataset_version import DatasetVersion
from evalarena.database.models.experiment import Experiment
from evalarena.database.models.training_run import TrainingRun
from evalarena.database.models.evaluation_metric import EvaluationMetric
from evalarena.database.models.benchmark import Benchmark
from evalarena.database.models.agent_run import AgentRun
from evalarena.database.models.tool_execution import ToolExecution


__all__ = [
    "Model",
    "ModelVersion",
    "Dataset",
    "DatasetVersion",
    "Experiment",
    "TrainingRun",
    "EvaluationMetric",
    "Benchmark",
    "AgentRun",
    "ToolExecution",
]