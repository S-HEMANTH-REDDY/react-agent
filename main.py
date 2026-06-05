"""Interactive CLI for the ReAct agent."""

import logging
import sys

from agent import ReActAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)


def main() -> None:
    agent = ReActAgent()
    print("ReAct Agent (type 'quit' to exit)\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        print()
        run = agent.run(question)

        print("\n--- Trace ---")
        for step in run.steps:
            print(f"  Step {step.step_num}: {step.tool}({step.tool_args})")
            print(f"    → {step.tool_result[:120]}")

        print(f"\nAnswer: {run.final_answer or '(no answer)'}")
        print(
            f"Steps: {run.total_steps}  |  Tokens: {run.total_tokens}  |  {run.elapsed_ms:.0f}ms"
        )
        if not run.success:
            print(f"Failure: {run.failure_reason}")
        print()


if __name__ == "__main__":
    main()
