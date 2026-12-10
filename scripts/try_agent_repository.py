# Verifies agent persistence, retries and security redaction.

from uuid import uuid4

from evalarena.database.connection import session_scope

from evalarena.database.repositories import (
    AgentRunRepository,
    ToolExecutionRepository,
)


class VerificationRollback(Exception):
    pass


def main():

    try:

        with session_scope() as session:

            agents = AgentRunRepository(session)
            tools = ToolExecutionRepository(session)

            # Create a temporary agent run.
            run = agents.create(
                agent_name="ManagerAgent",
                engine="python",
                objective="Verify agent database storage",
                configuration={
                    "verification": True,
                },
            )

            run_id = run.id

            assert run.status == "pending"

            print("Agent creation: SUCCESS")

            agents.update_status(
                run_id,
                "running",
            )

            print("Agent lifecycle: SUCCESS")

            call_id = uuid4()

            # Simulate a temporary tool failure.
            tools.record_execution(
                agent_run_id=run_id,
                agent_role="training",
                tool_name="measure",
                status="failed",
                duration_ms=50,
                call_id=call_id,
                attempt=1,
                error_type="TemporaryError",
            )

            # Simulate successful failure recovery.
            tools.record_execution(
                agent_run_id=run_id,
                agent_role="training",
                tool_name="measure",
                status="success",
                duration_ms=25,
                call_id=call_id,
                attempt=2,
                result={"accuracy": 0.98},
            )

            print("Retry tracking: SUCCESS")

            # Verify that secrets are not stored.
            secret = "synthetic-verification-secret"

            rejected = tools.record_execution(
                agent_run_id=run_id,
                agent_role="evaluation",
                tool_name="measure",
                status="rejected",
                duration_ms=1,
                arguments={
                    "password": secret,
                },
                security_details={
                    "reason": "Permission denied",
                },
            )

            assert secret not in str(rejected.arguments)

            print("Security redaction: SUCCESS")

            executions = tools.get_by_run(run_id)

            assert len(executions) == 3

            print("Tool execution history: SUCCESS")

            statistics = tools.get_tool_statistics(run_id)

            assert len(statistics) == 1

            stats = statistics[0]

            assert stats["total_calls"] == 3
            assert stats["successful_calls"] == 1
            assert stats["failed_calls"] == 1
            assert stats["rejected_calls"] == 1
            assert stats["retry_attempts"] == 1

            print("Tool statistics: SUCCESS")

            # Finish the agent run.
            agents.update_status(
                run_id,
                "completed",
                accepted=True,
                duration_ms=76,
                report={
                    "verification": True,
                },
            )

            details = agents.get_details(run_id)

            assert details.status == "completed"
            assert details.accepted is True
            assert len(details.tool_executions) == 3

            print("Agent completion: SUCCESS")

            # Prevent new tool calls after completion.
            try:

                tools.record_execution(
                    agent_run_id=run_id,
                    agent_role="training",
                    tool_name="measure",
                    status="success",
                    duration_ms=10,
                )

            except ValueError:

                print("Lifecycle protection: SUCCESS")

            else:

                raise AssertionError(
                    "Completed run accepted a new tool execution"
                )

            # Remove temporary verification data.
            raise VerificationRollback()

    except VerificationRollback:
        pass

    with session_scope() as session:

        agents = AgentRunRepository(session)

        assert agents.get_by_id(run_id) is None

        print("Transaction rollback: SUCCESS")

    print("Agent repository: PASSED")


if __name__ == "__main__":
    main()