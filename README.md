# OpenMul

A lightweight multi-agent system. One query goes in, four agents collaborate,
one clean answer comes out.

```
PLANNER → ANALYST ↔ CRITIC (max 2 iters) → SYNTHESIZER
```

- **PLANNER** — decomposes the query into sub-tasks.
- **ANALYST** — does the actual reasoning / calculation.
- **CRITIC** — reviews the analyst, suggests fixes, emits a `confidence=` score.
- **SYNTHESIZER** — combines validated outputs into the final user-facing answer.

A failsafe path skips the multi-agent dance for trivial queries (greetings,
one-shot arithmetic, very short prompts) and lets SYNTHESIZER answer directly.

## Install

```bash
pip install -e .                 # core (mock provider only)
pip install -e '.[openai]'       # add OpenAI support
pip install -e '.[anthropic]'    # add Anthropic support
pip install -e '.[http]'         # add Ollama support (httpx)
pip install -e '.[all,dev]'      # everything + test deps
```

## CLI

```bash
# default provider is "mock" — works with no API key, useful for plumbing tests
openmul "Explain the CAP theorem in 3 bullets."

# pick a provider explicitly
OPENMUL_PROVIDER=openai OPENAI_API_KEY=sk-... openmul "Summarise Raft."
openmul --provider anthropic "Write a haiku about merge sort."
openmul --provider ollama --verbose "Translate 'hello world' to Indonesian."

# any OpenAI-compatible endpoint (LiteLLM, DeepSeek, Z.ai/GLM, Groq, vLLM,
# OpenRouter, your own proxy, …): use `--provider custom` and point
# OPENMUL_BASE_URL at the /v1 root of that service.
OPENMUL_PROVIDER=custom \
OPENMUL_BASE_URL=https://example.com/v1 \
OPENMUL_API_KEY=sk-xxxxx \
OPENMUL_MODEL=glm-5.1 \
openmul "Summarise the GFS paper."
```

`--verbose` streams each agent's structured message to stderr so you can see
the planner / analyst / critic / synthesizer chain.

## Python API

```python
from openmul import run, OpenMul, MockProvider

# one-shot
result = run("What are the tradeoffs between gRPC and REST?", provider="openai")
print(result.answer)
print(result.confidence, result.iterations)

# reusable engine with a custom provider
engine = OpenMul(provider=MockProvider(), max_iterations=2, confidence_threshold=0.9)
result = engine.run("Explain TCP slow start.")
for msg in result.messages:
    print(msg.render())
```

## Configuration

| env var              | purpose                                                                 | default                       |
| -------------------- | ----------------------------------------------------------------------- | ----------------------------- |
| `OPENMUL_PROVIDER`   | `openai` \| `custom` \| `anthropic` \| `ollama` \| `mock`               | `mock`                        |
| `OPENMUL_MODEL`      | model name passed to the provider                                       | provider-specific             |
| `OPENMUL_BASE_URL`   | base URL for an OpenAI-compatible endpoint (used with `custom`/`openai`) | —                             |
| `OPENMUL_API_KEY`    | API key for the custom OpenAI-compatible endpoint                       | falls back to `OPENAI_API_KEY` |
| `OPENAI_API_KEY`     | required for OpenAI                                                     | —                             |
| `ANTHROPIC_API_KEY`  | required for Anthropic                                                  | —                             |
| `OLLAMA_BASE_URL`    | base URL for a local Ollama server                                      | `http://localhost:11434`      |

## Tests

```bash
pytest -q
```

The test suite uses a deterministic `MockProvider` so it runs without any API
keys or network access.

## License

MIT
