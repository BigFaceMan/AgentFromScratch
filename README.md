# AgentFromScratch

Python implementation of a small coding-agent stack inspired by `pi-mono`.

## Layers

- `model_ai`: provider/API normalization. It streams provider-specific responses as common `ModelEvent` objects.
- `agent_core`: generic agent loop. It owns message state, streams assistant updates, executes tool calls, and emits `AgentEvent` objects.
- `agent_coding`: coding-agent orchestration. It wires system prompts, file tools, workspace path guards, and JSONL sessions.
- `render`: user interaction layer. The first implementation is a console renderer.

## Run

Set a DeepSeek API key, then start the REPL:

```bash
export DEEPSEEK_API_KEY=...
python main.py
```

Run one prompt:

```bash
python main.py "Summarize this project"
```

Useful options:

```bash
python main.py --model deepseek-chat --cwd . --max-turns 8
python main.py --allow-bash "Run the tests and explain failures"
```

`bash` is disabled by default. Sessions are saved as JSONL under `.sessions/`.

## Test

```bash
pytest
```
