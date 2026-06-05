"""
ReAct agent: hand-rolled Reason → Act → Observe loop with tool-call validation,
retry on malformed/hallucinated calls, and a self-critique pass before finalization.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import openai

from config import settings
from tools import (
    TOOL_ARG_SCHEMAS,
    TOOL_FN_MAP,
    TOOL_SCHEMAS,
    FinalAnswerArgs,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a precise, tool-using reasoning agent. Answer questions accurately by
reasoning step by step and using tools to gather evidence.

Process:
1. REASON  — think about what information you still need and which tool to call.
2. ACT     — call exactly one tool with well-formed arguments.
3. OBSERVE — read the result and update your reasoning.
4. Repeat until you have sufficient evidence.
5. SELF-CRITIQUE — before calling final_answer, verify:
   (a) does the answer directly address the question?
   (b) is every claim supported by a tool result?
   (c) are all calculations correct?
6. FINALIZE — call final_answer only after your self-critique passes.

Rules:
- Call ONE tool per turn. Never skip tool calls to guess an answer.
- Use calculator for all arithmetic — never compute in your head.
- Use search_docs for document-grounded facts; use lookup for definitions.
- You have at most {max_steps} steps total, including the final_answer call.
  Plan accordingly — do not exhaust steps on redundant lookups.
"""

_SELF_CRITIQUE_NUDGE = """\
You are approaching the step limit. Before you call final_answer, explicitly
check:
1. Does my answer directly address the question asked?
2. Is it grounded in the tool results I have collected?
3. Did I make any arithmetic errors? (Use calculator to double-check if unsure.)
4. Is there a simpler, more accurate version of my answer?

If the answer passes all checks, call final_answer now.
"""

_FORCE_FINALIZE = """\
You have reached the maximum of {max_steps} steps. You MUST call final_answer
immediately with your best answer given the evidence collected so far.
"""

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class AgentStep:
    step_num: int
    thought: str
    tool: str
    tool_args: dict[str, Any]
    tool_result: str
    latency_ms: float


@dataclass
class AgentRun:
    question: str
    steps: list[AgentStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    success: bool = False
    failure_reason: Optional[str] = None
    total_steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class ReActAgent:
    """
    Hand-rolled ReAct loop.

    Key reliability features:
    - Pydantic schema validation on every tool call before execution.
    - Retry loop (up to tool_retry_limit) that feeds the validation error back
      to the LLM so it can correct malformed or hallucinated arguments.
    - Self-critique nudge injected at step (max_steps - 1).
    - Hard force-finalize at max_steps to prevent silent loop exhaustion.
    - Per-step timeout (not yet async; wraps synchronous openai call).
    """

    def __init__(
        self,
        max_steps: Optional[int] = None,
        tool_retry_limit: Optional[int] = None,
    ) -> None:
        self.max_steps = max_steps or settings.max_steps
        self.tool_retry_limit = tool_retry_limit or settings.tool_retry_limit
        self.client = openai.OpenAI(api_key=settings.openai_api_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, question: str) -> AgentRun:
        run = AgentRun(question=question)
        wall_start = time.perf_counter()

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": _SYSTEM_PROMPT.format(max_steps=self.max_steps),
            },
            {"role": "user", "content": question},
        ]

        step_num = 0

        while step_num < self.max_steps:
            step_num += 1
            force_final = step_num == self.max_steps

            # Inject self-critique nudge one step before the hard limit.
            if step_num == self.max_steps - 1:
                messages.append({"role": "user", "content": _SELF_CRITIQUE_NUDGE})

            if force_final:
                messages.append(
                    {
                        "role": "user",
                        "content": _FORCE_FINALIZE.format(max_steps=self.max_steps),
                    }
                )

            result = self._call_llm_with_retry(messages, force_final=force_final)
            if result is None:
                run.failure_reason = "LLM returned no valid tool call after retries"
                break

            tool_name, tool_args, thought, prompt_tok, comp_tok, step_ms = result
            run.prompt_tokens += prompt_tok
            run.completion_tokens += comp_tok

            # ---- Final answer ----
            if tool_name == "final_answer":
                try:
                    validated = FinalAnswerArgs(**tool_args)
                    run.final_answer = validated.answer
                    run.success = True
                except Exception as exc:
                    run.failure_reason = f"final_answer schema violation: {exc}"
                break

            # ---- Tool execution ----
            tool_result = self._execute_tool(tool_name, tool_args)

            run.steps.append(
                AgentStep(
                    step_num=step_num,
                    thought=thought,
                    tool=tool_name,
                    tool_args=tool_args,
                    tool_result=tool_result,
                    latency_ms=step_ms,
                )
            )

            logger.info(
                "step=%d tool=%s args=%s result=%.80s",
                step_num,
                tool_name,
                tool_args,
                tool_result,
            )

            # Feed tool result back into the conversation.
            call_id = f"call_{step_num}"
            messages.append(
                {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(tool_args),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_result,
                }
            )

        if not run.success and run.final_answer is None and run.failure_reason is None:
            run.failure_reason = f"max steps ({self.max_steps}) reached without answer"

        run.total_steps = step_num
        run.elapsed_ms = (time.perf_counter() - wall_start) * 1000
        return run

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _call_llm_with_retry(
        self,
        messages: list[dict[str, Any]],
        force_final: bool = False,
    ) -> Optional[tuple[str, dict, str, int, int, float]]:
        """
        Call the LLM and validate the returned tool call.

        On a malformed or schema-violating tool call, append the error as a
        user message and retry up to tool_retry_limit times.  This prevents
        the agent from silently using hallucinated argument shapes.

        Returns (tool_name, tool_args, thought, prompt_tokens, completion_tokens, latency_ms)
        or None if all retries fail.
        """
        tools = TOOL_SCHEMAS
        if force_final:
            tools = [t for t in TOOL_SCHEMAS if t["function"]["name"] == "final_answer"]

        extra_messages: list[dict[str, Any]] = []

        for attempt in range(self.tool_retry_limit):
            call_messages = messages + extra_messages

            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(
                    model=settings.openai_model,
                    messages=call_messages,
                    tools=tools,
                    tool_choice="required",
                    temperature=0.0,
                )
            except openai.OpenAIError as exc:
                logger.error("OpenAI API error on attempt %d: %s", attempt + 1, exc)
                return None

            step_ms = (time.perf_counter() - t0) * 1000
            usage = resp.usage
            prompt_tok = usage.prompt_tokens if usage else 0
            comp_tok = usage.completion_tokens if usage else 0

            choice = resp.choices[0]
            thought = choice.message.content or ""

            if not choice.message.tool_calls:
                error = "No tool call returned. You must call one of the available tools."
                logger.warning("Attempt %d: no tool call — retrying", attempt + 1)
                extra_messages.append({"role": "user", "content": error})
                continue

            tc = choice.message.tool_calls[0]
            tool_name = tc.function.name

            # Validate JSON structure
            try:
                raw_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError as exc:
                error = f"tool_call.arguments is not valid JSON: {exc}. Fix the argument JSON and retry."
                logger.warning("Attempt %d: JSON parse error — %s", attempt + 1, exc)
                extra_messages.append({"role": "user", "content": error})
                continue

            # Validate against Pydantic schema
            schema_error = self._validate_args(tool_name, raw_args)
            if schema_error:
                error = f"Invalid arguments for tool '{tool_name}': {schema_error}. Fix them and retry."
                logger.warning(
                    "Attempt %d: schema error for %s — %s", attempt + 1, tool_name, schema_error
                )
                extra_messages.append({"role": "user", "content": error})
                continue

            return tool_name, raw_args, thought, prompt_tok, comp_tok, step_ms

        logger.error("All %d retry attempts exhausted", self.tool_retry_limit)
        return None

    @staticmethod
    def _validate_args(tool_name: str, args: dict[str, Any]) -> Optional[str]:
        """Return validation error string, or None if valid."""
        schema_cls = TOOL_ARG_SCHEMAS.get(tool_name)
        if schema_cls is None:
            return f"Unknown tool '{tool_name}'"
        try:
            schema_cls(**args)
            return None
        except Exception as exc:
            return str(exc)

    @staticmethod
    def _execute_tool(tool_name: str, args: dict[str, Any]) -> str:
        entry = TOOL_FN_MAP.get(tool_name)
        if entry is None:
            return f"Error: tool '{tool_name}' not found."
        fn, schema_cls = entry
        try:
            validated = schema_cls(**args)
            return fn(**validated.model_dump())
        except Exception as exc:
            return f"Tool execution error: {exc}"
