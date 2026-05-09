from __future__ import annotations

from collections.abc import Iterable

from agent_core import Agent, AgentConfig, AgentEvent
from model_ai.client import ModelClient
from model_ai.providers import DeepSeekModelClient

from .config import CodingAgentConfig
from .session import JsonlSessionStore
from .tools import default_coding_tools


class CodingAgent:
    def __init__(self, config: CodingAgentConfig | None = None, *, model_client: ModelClient | None = None) -> None:
        self.config = config or CodingAgentConfig()
        self.config.cwd = self.config.cwd.resolve()
        self.session = JsonlSessionStore(self.config.resolved_session_dir())
        self.agent = Agent(
            AgentConfig(
                model_client=model_client or DeepSeekModelClient(),
                model=self.config.model,
                system_prompt=build_system_prompt(self.config),
                cwd=self.config.cwd,
                tools=default_coding_tools(allow_bash=self.config.allow_bash),
                max_turns=self.config.max_turns,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                reasoning_effort=self.config.reasoning_effort,  # type: ignore[arg-type]
            )
        )
        self.agent.subscribe(self.session.append_event)

    def prompt(self, text: str) -> Iterable[AgentEvent]:
        return self.agent.prompt(text)

    def continue_run(self) -> Iterable[AgentEvent]:
        return self.agent.continue_run()


def build_system_prompt(config: CodingAgentConfig) -> str:
    bash_policy = (
        "The bash tool is available. Use it for focused inspection and verification commands."
        if config.allow_bash
        else "The bash tool is not available unless the user starts the program with --allow-bash."
    )
    return f"""You are a pragmatic coding agent working in this workspace:
{config.cwd}

Use tools to inspect files before changing them. Keep edits scoped to the user's request.
When modifying files, prefer read_file followed by edit_file for small changes and write_file for new files.
Use grep and list_files to find relevant code. {bash_policy}
After changes, explain what changed and what verification was performed."""
