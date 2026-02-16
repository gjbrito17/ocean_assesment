# OCEAN -- Big Five Personality Assessment

A conversational AI agent that assesses personality through the **Big Five (OCEAN)** model.

This project aims for the C option.

---

## Setup

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), and an OpenAI-compatible
LLM server (e.g. LM Studio)

```bash
git clone
cd ocean_project
uv sync
cp .env.example .env
# Edit .env with your LLM server details
```

### Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` | LLM API endpoint |
| `LLM_API_KEY` | `lm-studio` | API key |
| `LLM_MODEL` | `local-model` | Model identifier (without `openai/` prefix) |
| `LLM_TEMPERATURE` | `0.3` | Sampling temperature |
| `LLM_MAX_TOKENS` | `7168` | Max tokens per response |

---

## Running

```bash
uv run ocean            # start the interview
uv run ocean -v         # with INFO logging
uv run ocean -vv        # with DEBUG logging
```

---

## Tests

```bash
uv run pytest                       # unit + integration (no LLM needed)
uv run pytest tests/unit -v         # unit only
uv run pytest tests/integration -v  # integration only
uv run pytest tests/e2e -v          # end-to-end (requires running LLM)
```

| Suite | What it tests | LLM required? |
|---|---|---|
| **Unit** (`tests/unit/`) | Domain entity validation, service orchestration logic with fakes | No |
| **Integration** (`tests/integration/`) | Full interview loop + assessment with scripted fake responses | No |
| **E2E** (`tests/e2e/`) | Real LLM interviews a simulated user (LLM based), produces an actual profile

---

## Architecture

The codebase follows a layered architecture. Dependencies point 
inward, outer layers depend on inner layers.

```
Presentation  -->  Application  -->  Domain
     |                 |
     v                 v
Infrastructure --------+
```

| Layer | Location | Responsibility |
|---|---|---|
| **Domain** | `src/domain/` | Core business rules. |
| **Application** | `src/application/` | Use-case orchestration and port interfaces. |
| **Infrastructure** | `src/infrastructure/` | Concrete implementations and config. |
| **Presentation** | `src/presentation/` | CLI terminal interface using `rich`. |

### Project structure

```
src/
├── domain/
│   └── entities/
│       ├── dimension.py
│       ├── personality.py
│       └── conversation.py
├── application/
│   ├── ports/
│   │   └── llm_repository.py      # LLMRepository ABC
│   └── services/
│       ├── conversation_service.py # Manages interview loop and state
│       └── assessment_service.py   # Orchestrates personality scoring
├── infrastructure/
│   ├── config/
│   │   └── settings.py            # Pydantic Settings
│   └── repositories/
│       └── dspy_repository.py      # DSPy based llm calls
└── presentation/
    ├── cli.py                      # Terminal UI
    └── schemas.py                  # Display-only schemas

tests/
├── conftest.py                     # FakeLLMRepository + shared fixtures
├── unit/
│   ├── test_entities.py
│   ├── test_conversation_service.py
│   └── test_assessment_service.py
├── integration/
│   └── test_full_assessment.py
└── e2e/
    └── test_live_conversation.py

manual_test.txt                     # cli example output
e2e_test_transcript.txt             # already run e2e test
```

---


## Analysis & Further work

A layered architecture was adopted to keep the repository easy to understand. This structure allows clear separation of concerns.

This version does not implement an agentic or tool-based architecture. The following paper explores the multi-agent approach for personality assesment.

https://aclanthology.org/2025.coling-main.382/

Using several models could've improved the single-model bias (qwen3-8b in this case). Howver, due to time constraints multi-agent and tool calling approaches were considered out of the scope of the technical assesment.

Using only one model can introduce systematic bias due to model-specific tendencies and training data. A better solution that I have thought about is using some embeddings models fine-tuned for this kind of tasks.

e.g.: https://huggingface.co/Minej/bert-base-personality

Or even combining datasets such as Pandora (https://aclanthology.org/2021.socialnlp-1.12/) with recent approaches like GEPA (https://arxiv.org/abs/2507.19457). 

Finally, while DSPy was incorporated primarily to structure LLM interactions and enable prompt optimization, its full capabilities (e.g., evaluation-driven refinement, prompt optimization, etc.) have not yet been fully explored. 

Further experimentation with DSPy could improve prompt robustness, scoring consistency, and overall system reliability.