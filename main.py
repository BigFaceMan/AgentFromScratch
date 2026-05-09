from __future__ import annotations

import argparse
from pathlib import Path

from agent_coding import CodingAgent, CodingAgentConfig
from render import ConsoleRenderer


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Python coding agent.")
    parser.add_argument("prompt", nargs="*", help="Prompt to run once. If omitted, starts an interactive REPL.")
    parser.add_argument("--model", default=None, help="Model name. Defaults to AGENT_MODEL or deepseek-chat.")
    parser.add_argument("--cwd", default=".", help="Workspace directory.")
    parser.add_argument("--session-dir", default=None, help="Directory for JSONL session logs.")
    parser.add_argument("--max-turns", type=int, default=8, help="Maximum LLM/tool loop turns per prompt.")
    parser.add_argument("--allow-bash", action="store_true", help="Enable the bash tool.")
    parser.add_argument("--show-reasoning", action="store_true", help="Print reasoning deltas to stderr when present.")
    args = parser.parse_args()

    config = CodingAgentConfig(
        cwd=Path(args.cwd),
        session_dir=Path(args.session_dir) if args.session_dir else None,
        max_turns=args.max_turns,
        allow_bash=args.allow_bash,
    )
    if args.model:
        config.model = args.model

    coding_agent = CodingAgent(config)
    renderer = ConsoleRenderer(show_reasoning=args.show_reasoning)
    coding_agent.agent.subscribe(renderer.handle)

    prompt = " ".join(args.prompt).strip()
    if prompt:
        _drain(coding_agent.prompt(prompt))
        print(f"session: {coding_agent.session.path}")
        return

    print(f"AgentFromScratch session: {coding_agent.session.path}")
    print("Type /quit to exit.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not text:
            continue
        if text in {"/quit", "/exit"}:
            break

        _drain(coding_agent.prompt(text))


def _drain(events) -> None:
    for _ in events:
        pass


if __name__ == "__main__":
    main()
