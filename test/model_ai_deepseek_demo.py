'''
Author: ssp
Date: 2026-05-08 22:12:08
LastEditTime: 2026-05-08 23:03:00
'''
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_ai import DeepSeekModelClient, ModelRequest, ReasoningDeltaEvent, TextDeltaEvent, UsageEvent, UserMessage


def load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def main() -> None:
    load_dotenv()

    client = DeepSeekModelClient(timeout=30)
    request = ModelRequest(
        model="deepseek-v4-pro",
        system="You are a helpful assistant",
        messages=[UserMessage("你好, 你是谁?")],
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
    )

    for event in client.stream(request):
        if isinstance(event, ReasoningDeltaEvent):
            print(event.delta, end="", flush=True)
        elif isinstance(event, TextDeltaEvent):
            print(event.delta, end="", flush=True)
        elif isinstance(event, UsageEvent):
            print("\n\nUsage:", event.usage)

    print()


if __name__ == "__main__":
    main()
