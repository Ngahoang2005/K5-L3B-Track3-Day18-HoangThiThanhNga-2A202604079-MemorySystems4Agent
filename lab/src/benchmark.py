from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read a benchmark dataset encoded as a UTF-8 JSON list."""
    with Path(path).open("r", encoding="utf-8") as handle:
        conversations = json.load(handle)
    if not isinstance(conversations, list):
        raise ValueError("Dataset phải là một danh sách conversation")
    return conversations


def recall_points(answer: str, expected: list[str]) -> float:
    """Score recall as 1 for all facts, .5 for some, and 0 for none/empty."""
    if not expected:
        return 0.0
    normalized_answer = unicodedata.normalize("NFC", answer or "").casefold()
    found = sum(
        1
        for item in expected
        if unicodedata.normalize("NFC", str(item)).casefold() in normalized_answer
    )
    if found == len(expected):
        return 1.0
    return 0.5 if found else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """A transparent 0–5 heuristic: nonempty answer earns 1, recall adds 4."""
    if not answer or not answer.strip():
        return 0.0
    return 1.0 + 4.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent while keeping expected answers outside its inputs.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    agent_tokens = 0
    prompt_tokens = 0
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    used_threads: set[str] = set()
    user_ids = {str(conversation["user_id"]) for conversation in conversations}
    initial_sizes = {user: agent.memory_file_size(user) for user in user_ids}

    def send_turn(user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        nonlocal agent_tokens, prompt_tokens
        before_agent = agent.token_usage(thread_id)
        before_prompt = agent.prompt_token_usage(thread_id)
        result = agent.reply(user_id, thread_id, message)
        if not isinstance(result, dict) or not isinstance(result.get("response"), str):
            raise TypeError("agent.reply() phải trả dict có response dạng chuỗi")
        agent_tokens += agent.token_usage(thread_id) - before_agent
        prompt_tokens += agent.prompt_token_usage(thread_id) - before_prompt
        used_threads.add(thread_id)
        return result

    for conversation in conversations:
        user_id = str(conversation["user_id"])
        conversation_id = str(conversation["id"])
        training_thread = f"train::{conversation_id}"

        for turn in conversation.get("turns", []):
            send_turn(user_id, training_thread, str(turn))

        # Recall runs immediately after its conversation. Each question gets a
        # separate empty thread; expected_contains is used only by the scorer.
        for index, recall in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"recall::{conversation_id}::{index}"
            result = send_turn(user_id, recall_thread, str(recall["question"]))
            expected = list(recall.get("expected_contains", []))
            answer = result["response"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    final_sizes = {user: agent.memory_file_size(user) for user in user_ids}
    growth = sum(final_sizes[user] - initial_sizes[user] for user in user_ids)
    compactions = sum(agent.compaction_count(thread) for thread in used_threads)
    count = len(recall_scores)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=sum(recall_scores) / count if count else 0.0,
        response_quality=sum(quality_scores) / count if count else 0.0,
        memory_growth_bytes=growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark results as the six required metric columns."""
    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        values = (
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        )
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    """Run Standard and Stress suites with isolated, offline agent state.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    datasets = (
        ("Standard", config.data_dir / "conversations.json"),
        ("Stress", config.data_dir / "advanced_long_context.json"),
    )
    for suite_name, dataset_path in datasets:
        conversations = load_conversations(dataset_path)
        with tempfile.TemporaryDirectory(prefix=f"memory-benchmark-{suite_name.lower()}-") as temp_dir:
            isolated_root = Path(temp_dir)
            baseline_config = replace(config, state_dir=isolated_root / "baseline")
            advanced_config = replace(config, state_dir=isolated_root / "advanced")
            baseline = BaselineAgent(baseline_config, force_offline=True)
            advanced = AdvancedAgent(advanced_config, force_offline=True)
            rows = [
                run_agent_benchmark("Baseline", baseline, conversations, baseline_config),
                run_agent_benchmark("Advanced", advanced, conversations, advanced_config),
            ]
            print(f"## {suite_name} benchmark\n")
            print(format_rows(rows))
            print()


if __name__ == "__main__":
    main()
