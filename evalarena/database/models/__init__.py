# Registers all EvalArena database models.

from evalarena.database.models.model import Model
from evalarena.database.models.auth import ApiKey, AuditEvent, PlatformSetting, RefreshSession, User
from evalarena.database.models.job import Job
from evalarena.database.models.model_version import ModelVersion
from evalarena.database.models.dataset import Dataset
from evalarena.database.models.dataset_version import DatasetVersion
from evalarena.database.models.experiment import Experiment
from evalarena.database.models.training_run import TrainingRun
from evalarena.database.models.evaluation_metric import EvaluationMetric
from evalarena.database.models.benchmark import Benchmark
from evalarena.database.models.agent_run import AgentRun
from evalarena.database.models.tool_execution import ToolExecution
from evalarena.database.models.vector_store import AgentMemoryEmbedding, DocumentEmbedding, VectorCollection


__all__ = [
    "Model",
    "ApiKey",
    "AuditEvent",
    "PlatformSetting",
    "RefreshSession",
    "User",
    "ModelVersion",
    "Dataset",
    "DatasetVersion",
    "Experiment",
    "TrainingRun",
    "EvaluationMetric",
    "Benchmark",
    "AgentRun",
    "ToolExecution",
    "AgentMemoryEmbedding",
    "DocumentEmbedding",
    "VectorCollection",
]
