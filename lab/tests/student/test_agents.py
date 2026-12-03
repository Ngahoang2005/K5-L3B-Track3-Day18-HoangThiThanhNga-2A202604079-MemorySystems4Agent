from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path):
    """Give each test its own disk state and a low threshold for compact tests."""
    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "isolated-state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Check profile creation, readback, one-occurrence edit, and size."""
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("learner")  # missing profile has a safe default

    original = "Tên: An | Tên: An"
    edited = "Tên: Bình | Tên: An"
    path = store.write_text("learner", original)
    assert path == store.path_for("learner")
    assert store.read_text("learner") == original
    assert store.edit_text("learner", "Tên: An", "Tên: Bình") is True
    assert store.read_text("learner") == edited
    assert store.edit_text("learner", "không tồn tại", "x") is False
    assert store.file_size("learner") == len(edited.encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Long input should compact while retaining the latest user turn/reply."""
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    final_message = ""
    final_response = ""
    for index in range(8):
        final_message = f"Bối cảnh dài để kích hoạt compact số {index}. " * 12
        final_response = agent.reply("reader", "compact", final_message)["response"]

    context = agent.compact_memory.context("compact")
    assert agent.compaction_count("compact") > 0
    assert context["summary"].strip()
    assert context["messages"][-2:] == [
        {"role": "user", "content": final_message},
        {"role": "assistant", "content": final_response},
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced reloads facts after restart; Baseline forgets in a fresh thread."""
    config = make_config(tmp_path)
    writer = AdvancedAgent(config, force_offline=True)
    writer.reply("person", "learning", "Mình tên là Lan Anh. Mình đang sống ở Huế.")

    restarted = AdvancedAgent(config, force_offline=True)
    recalled = restarted.reply("person", "fresh", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "lan anh" in recalled
    assert "huế" in recalled

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("person", "old", "Mình tên là Lan Anh.")
    fresh_answer = baseline.reply("person", "new", "Mình tên gì?")["response"].casefold()
    assert "lan anh" not in fresh_answer
    assert baseline.memory_file_size("person") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Advanced compact history should process fewer prompt tokens than Baseline."""
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(30):
        message = (f"Bối cảnh kỹ thuật dài số {index}, dùng để đo tải prompt. " * 10)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    assert advanced.compaction_count("long") > 0
    assert advanced.prompt_token_usage("long") > 0
    assert advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
