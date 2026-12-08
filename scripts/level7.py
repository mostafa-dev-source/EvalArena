"""Compatibility entry point for the AI agent demos."""

if __package__:
    from .run_agent_demos import DEMOS as DEMOS, main
else:
    from run_agent_demos import DEMOS as DEMOS, main


if __name__ == "__main__":
    main()
