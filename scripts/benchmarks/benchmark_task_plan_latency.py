"""Measure TaskPlan prompt construction and successful-plan cache latency.

This benchmark never contacts an external LLM.  It injects a deterministic
Anthropic-shaped client so latency changes are attributable to local planner
overhead only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.planner import RealLLMPlanner


class _Messages:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        plan = {
            "schema_version": 1,
            "task_text": "walk forward",
            "planner_type": "real_llm",
            "skills": [
                {
                    "intent": "walk forward",
                    "canonical_skill": "walk_forward",
                    "params": {},
                    "constraints": {},
                    "fallback": {"on_missing": "invoke_motion_source_selector"},
                }
            ],
            "warnings": [],
        }
        return {"content": [{"text": json.dumps(plan)}]}


class _Client:
    def __init__(self) -> None:
        self.messages = _Messages()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()
    repetitions = max(2, int(args.repetitions))

    client = _Client()
    planner = RealLLMPlanner(
        api_key="benchmark-key",
        client=client,
        repo_root=REPO_ROOT,
        plan_cache_size=repetitions,
    )
    prompt_started = perf_counter()
    planner._build_user_prompt("stand ready")
    cold_prompt_ms = (perf_counter() - prompt_started) * 1000.0
    prompt_started = perf_counter()
    planner._build_user_prompt("stand ready")
    warm_prompt_ms = (perf_counter() - prompt_started) * 1000.0

    timings = []
    for _ in range(repetitions):
        started = perf_counter()
        planner.plan_structured("walk forward")
        timings.append((perf_counter() - started) * 1000.0)

    print(json.dumps({
        "repetitions": repetitions,
        "provider_calls": client.messages.calls,
        "first_plan_ms": round(timings[0], 3),
        "median_warm_plan_ms": round(median(timings[1:]), 3),
        "cold_prompt_ms": round(cold_prompt_ms, 3),
        "warm_prompt_ms": round(warm_prompt_ms, 3),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
