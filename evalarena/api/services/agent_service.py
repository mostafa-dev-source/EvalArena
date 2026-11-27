# Connects the API to the multi-agent system and runs agents securely.

from pathlib import Path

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

    def __init__(self, directory="experiments"):

        self.directory = Path(directory)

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