"""
Evaluation harness for the ReAct agent.

Runs every task in eval_tasks.json, scores each run against expected keywords,
and prints a summary table with task-success rate and per-task step/token counts.

Usage:
    python eval.py
    python eval.py --max-steps 8 --verbose
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from agent import AgentRun, ReActAgent

TASKS_FILE = Path(__file__).parent / "eval_tasks.json"


def load_tasks() -> list[dict]:
    with open(TASKS_FILE) as f:
        return json.load(f)


def score_run(run: AgentRun, expected_keywords: list[str]) -> bool:
    """Keyword match: any expected keyword present in final answer → pass."""
    if not run.success or not run.final_answer:
        return False
    answer_lower = run.final_answer.lower()
    return any(kw.lower() in answer_lower for kw in expected_keywords)


def run_eval(max_steps: int = 10, verbose: bool = False) -> list[dict]:
    tasks = load_tasks()
    agent = ReActAgent(max_steps=max_steps)

    results: list[dict] = []

    for i, task in enumerate(tasks, start=1):
        print(f"[{i:02d}/{len(tasks)}] {task['question'][:65]}", end="  ", flush=True)
        run = agent.run(task["question"])
        passed = score_run(run, task["expected_keywords"])
        status = "PASS" if passed else "FAIL"
        print(
            f"{status}  steps={run.total_steps}  tokens={run.total_tokens}  {run.elapsed_ms:.0f}ms"
        )
        if verbose and not passed:
            print(f"         answer:  {run.final_answer or '(none)'}")
            if run.failure_reason:
                print(f"         reason:  {run.failure_reason}")

        results.append(
            {
                "id": task["id"],
                "category": task.get("category", ""),
                "question": task["question"],
                "passed": passed,
                "steps": run.total_steps,
                "tokens": run.total_tokens,
                "elapsed_ms": run.elapsed_ms,
                "answer": run.final_answer,
                "failure_reason": run.failure_reason,
            }
        )

    # --------------- Summary ---------------
    n = len(results)
    passed_n = sum(1 for r in results if r["passed"])
    success_rate = passed_n / n * 100
    avg_steps = statistics.mean(r["steps"] for r in results)
    avg_tokens = statistics.mean(r["tokens"] for r in results)
    avg_latency = statistics.mean(r["elapsed_ms"] for r in results)
    p95_steps = sorted(r["steps"] for r in results)[int(0.95 * n)]

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Tasks evaluated:    {n}")
    print(f"  Task success rate:  {success_rate:.1f}%  ({passed_n}/{n})")
    print(f"  Avg steps/task:     {avg_steps:.2f}")
    print(f"  P95 steps/task:     {p95_steps}")
    print(f"  Avg tokens/task:    {avg_tokens:.0f}")
    print(f"  Avg latency:        {avg_latency:.0f} ms")
    print("=" * 60)

    # Per-category breakdown
    categories = sorted({r["category"] for r in results if r["category"]})
    if categories:
        print("\nPer-category breakdown:")
        for cat in categories:
            cat_results = [r for r in results if r["category"] == cat]
            cat_passed = sum(1 for r in cat_results if r["passed"])
            print(
                f"  {cat:<12} {cat_passed}/{len(cat_results)}  "
                f"avg_steps={statistics.mean(r['steps'] for r in cat_results):.2f}"
            )

    # Failure analysis
    failures = [r for r in results if not r["passed"]]
    if failures:
        print(f"\nFailures ({len(failures)}):")
        for r in failures:
            reason = r["failure_reason"] or "wrong/incomplete answer"
            print(f"  [{r['id']:02d}] {r['question'][:55]}: {reason}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the ReAct agent.")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    results = run_eval(max_steps=args.max_steps, verbose=args.verbose)
    passed = sum(1 for r in results if r["passed"])
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
