# Tool-Using ReAct Agent with Self-Reflection

A hand-rolled ReAct (Reason → Act → Observe) agent loop built on OpenAI function calling.  The goal is to understand what sits *under* frameworks like LangChain before reaching for them — the retry logic, schema enforcement, and self-critique pass are all explicit in the code.

## Architecture

```
Question
   │
   ▼
┌─────────────────────────────────────────────────────┐
│  ReAct Loop  (max N steps)                          │
│                                                     │
│   REASON  ──►  ACT (one tool call)  ──►  OBSERVE   │
│      ▲                                      │       │
│      └──────────────────────────────────────┘       │
│                                                     │
│   At step N-1: inject self-critique nudge           │
│   At step N:   force final_answer                   │
└──────────────────┬──────────────────────────────────┘
                   │
              final_answer
```

### Tools

| Tool | Description |
|------|-------------|
| `search_docs` | BM25 keyword search over an in-memory document store |
| `lookup` | Inline knowledge-base lookup for definitions and concepts |
| `calculator` | Arithmetic over an allow-list of AST nodes and math functions; no `eval`, exponents capped |
| `final_answer` | Submits the final answer — triggers loop exit |

### Reliability features

1. **Pydantic schema validation** — every tool call is validated against its schema before execution.  Malformed argument shapes or wrong types are caught immediately.
2. **Retry on invalid calls** — when validation fails, the error is fed back to the LLM as a user message and retried up to `TOOL_RETRY_LIMIT` times.  This handles hallucinated argument names and type mismatches.
3. **Self-critique pass** — one step before the hard limit, the agent is prompted to verify completeness, groundedness, and arithmetic correctness before finalizing.
4. **Hard force-finalize** — at `MAX_STEPS`, a forced instruction makes the agent submit its best answer rather than silently exhausting the loop.
5. **Graceful timeouts** — API errors are caught and surfaced in `AgentRun.failure_reason` rather than crashing.

## Quick start

```bash
# 1. Clone and install
git clone https://github.com/Hemanth-UF-CS/react-agent.git
cd react-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY

# 3. Interactive demo
python main.py

# 4. Run evaluation
python eval.py --verbose
```

## Evaluation

The eval set contains **30 multi-step tasks** across three categories:

| Category | Description |
|----------|-------------|
| `math`   | Pure arithmetic requiring one or more calculator calls |
| `lookup` | Factual retrieval requiring lookup/search_docs |
| `search` | Compound questions requiring multiple tool calls |

After running `python eval.py`, the harness reports:

- **Task success rate** — fraction of tasks answered correctly
- **Average steps per task** — efficiency metric; lower is better
- **P95 steps** — captures worst-case planning behavior
- **Average tokens per task** — cost proxy
- **Per-category breakdown** — shows where the planner struggles

The eval calls the OpenAI API, so it needs `OPENAI_API_KEY` and costs a few cents per run.

## Project structure

```
react-agent/
├── agent.py          # ReAct loop — reason/act/observe, retry, self-critique
├── tools.py          # Tool implementations and Pydantic schemas
├── config.py         # Settings via pydantic-settings (.env)
├── eval.py           # Evaluation harness
├── eval_tasks.json   # 30 multi-step tasks with expected keywords
├── tests/            # offline unit tests for the tools (pytest)
├── main.py           # Interactive CLI
├── requirements.txt
└── .env.example
```

## Tests

```bash
pip install -r requirements.txt pytest
pytest -q          # offline: calculator safety, search, schemas (also run in CI)
```

## Design decisions

**Why hand-roll the loop instead of using LangChain?**
Writing the loop from scratch forces you to handle every edge case explicitly: what happens when the model returns no tool call, when JSON is malformed, when a tool times out, when the model loops on the same tool call.  The result is a loop you can explain line by line in an interview.

**Why Pydantic for tool schemas?**
OpenAI function calling returns JSON strings — Pydantic turns schema violations into structured errors that can be fed back as precise correction messages rather than generic "try again" prompts.

**Why a self-critique step?**
Empirically, models finalize too early on multi-hop questions.  The explicit nudge before the hard limit catches most premature finalizations without requiring a separate critic model.
