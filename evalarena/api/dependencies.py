# Provides shared services and database sessions to API endpoints.

from evalarena.database.connection import get_db

from evalarena.api.services.llm_service import LLMService
from evalarena.api.services.rag_service import RAGService
from evalarena.api.services.rag_evaluation_service import (
    RAGEvaluationService,
)
from evalarena.api.services.neural_training_service import (
    NeuralTrainingService,
)
from evalarena.api.services.agent_service import AgentService


# Reuse service instances instead of loading models repeatedly.
llm_service = LLMService()
rag_service = RAGService()
rag_evaluation_service = RAGEvaluationService()
neural_training_service = NeuralTrainingService()
agent_service = AgentService()


def get_llm_service():
    return llm_service


def get_rag_service():
    return rag_service


def get_rag_evaluation_service():
    return rag_evaluation_service


def get_neural_training_service():
    return neural_training_service


def get_agent_service():
    return agent_service