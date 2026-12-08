# Connects the API to the multi-agent system and runs agents securely.

from pathlib import Path
from uuid import UUID

from sqlalchemy import select

from evalarena.api.services.iris_training_persistence import iris_experiment
from evalarena.database.models import Dataset, DatasetVersion
from evalarena.database.repositories import ExperimentRepository
from evalarena.database.services.agent_persistence_service import AgentPersistenceService

from evalarena.agents.team import (
    ManagerAgent,
    TeamResult,
    specialists,
    engineering_plan,
)

from evalarena.agents.security import (
    SecurityGate,
    ToolPolicy,
)

from evalarena.api.schemas.agents import AgentRunRequest


class AgentService:

    def __init__(self, directory="experiments", *, persistence: AgentPersistenceService | None = None):

        self.directory = Path(directory)
        self.persistence = persistence

    def create_security_gate(self):

        policies = {
            "measure": ToolPolicy(
                roles={"training"},
                category="compute",
            ),
            "rank_experiments": ToolPolicy(
                roles={"evaluation"},
                category="read",
            ),
            "assess_gap": ToolPolicy(
                roles={"evaluation"},
            ),
            "hallucination": ToolPolicy(
                roles={"evaluation"},
            ),
            "optimize": ToolPolicy(
                roles={"optimization"},
            ),
            "audit": ToolPolicy(
                roles={"security"},
            ),
        }

        return SecurityGate(
            policies,
            root=self.directory,
            max_requests=32,
        )

    def run(self, request: AgentRunRequest) -> TeamResult:

        directory = specialists(self.directory)

        manager = ManagerAgent(directory)

        plan = engineering_plan(request.dataset)

        security = self.create_security_gate()

        return manager.run(
            plan,
            session=request.session,
            engine=request.engine,
            security=security,
        )

    def run_persistent(self, request: AgentRunRequest) -> tuple[UUID, TeamResult]:
        persistence = self.persistence or AgentPersistenceService()
        plan = engineering_plan(request.dataset)
        specification = iris_experiment("LogisticRegression", "scikit-learn", {}, "iris-holdout-20-seed-42")

        def load_verified_experiments(dataset_name: str) -> list[dict]:
            with persistence.transaction() as session:
                dataset_version = session.scalar(select(DatasetVersion).join(Dataset).where(
                    Dataset.name == dataset_name, DatasetVersion.version == specification.dataset_version,
                ))
                if dataset_version is None:
                    return []
                ranked = ExperimentRepository(session).get_leaderboard(
                    dataset_version.id, evaluation_protocol=specification.evaluation_protocol, limit=100,
                )
                return [{"experiment_id": str(row["experiment_id"]), "model": row["model_name"],
                         "dataset": row["dataset_name"], "accuracy": row["score"]} for row in ranked]

        return persistence.run(
            request.engine, request.dataset, plan,
            lambda observer: ManagerAgent(
                specialists(load_experiment_records=load_verified_experiments),
            ).run(plan, session=request.session, engine=request.engine, security=self.create_security_gate(),
                  tool_observer=observer, retry_operations=frozenset({"rank_experiments"})),
        )
