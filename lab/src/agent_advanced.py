from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Offline agent with in-thread, compact, and persistent user memory.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return an offline reply and account for its prompt and output tokens.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        # Persist only extracted, stable profile facts. Existing fields are
        # replaced in place so corrections supersede old values.
        updates = extract_profile_updates(message)
        profile = self.profile_store.read_text(user_id)
        for key, value in updates.items():
            label = PROFILE_FIELDS[key]
            line = f"- {label}: {value}"
            pattern = re.compile(rf"(?m)^- {re.escape(label)}:.*$")
            if pattern.search(profile):
                profile = pattern.sub(lambda _match, replacement=line: replacement, profile, count=1)
            else:
                profile = profile.rstrip() + "\n" + line + "\n"
        if updates:
            self.profile_store.write_text(user_id, profile)

        # Add the user turn before measuring this turn's context so the input
        # message is counted exactly once.
        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)

        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile) + estimate_tokens(context["summary"])
        total += sum(estimate_tokens(item["content"]) for item in context["messages"])
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        profile = self.profile_store.read_text(user_id)
        facts: dict[str, str] = {}
        for key, label in PROFILE_FIELDS.items():
            match = re.search(rf"(?m)^- {re.escape(label)}:\s*(.*?)\s*$", profile)
            if match:
                facts[key] = match.group(1)

        if not facts:
            return "Mình chưa có thông tin phù hợp để trả lời câu hỏi này."

        query = message.casefold()
        categories: list[str] = []
        intents = (
            ("name", ("tên", "là ai", "mình là ai")),
            ("location", ("ở đâu", "nơi ở", "nơi mình đang sống", "đang ở", "sống ở")),
            ("profession", ("nghề", "công việc", "làm gì")),
            ("response_style", ("style", "phong cách", "trả lời", "bullet", "trình bày")),
            ("interests", ("quan tâm", "sở thích", "thích gì", "mối quan tâm")),
            ("favorite_drink", ("đồ uống", "uống gì", "thức uống")),
            ("favorite_food", ("món ăn", "ăn gì", "món yêu thích")),
            ("pet", ("thú cưng", "nuôi con", "nuôi gì", "con gì")),
        )
        for key, phrases in intents:
            if key in facts and any(phrase in query for phrase in phrases):
                categories.append(key)

        # Broad identity/recall questions can be answered with all known facts.
        if not categories:
            broad_recall = any(word in query for word in ("nhắc lại", "mô tả", "tóm tắt", "nhớ gì", "biết"))
            if query.rstrip().endswith("?") or broad_recall:
                # For broad recall questions, return the current profile. This
                # also ensures an old value in the question is answered with
                # the latest corrected value stored in User.md.
                categories = list(facts)
            else:
                return "Mình đã ghi nhận thông tin bạn vừa chia sẻ."

        labels = {
            "name": "Tên",
            "location": "Nơi ở hiện tại",
            "profession": "Nghề nghiệp hiện tại",
            "response_style": "Style trả lời",
            "interests": "Mối quan tâm",
            "favorite_drink": "Đồ uống yêu thích",
            "favorite_food": "Món ăn yêu thích",
            "pet": "Thú cưng",
        }
        return "\n".join(f"- {labels[key]}: {facts[key]}" for key in categories)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        # Live mode is optional bonus work; CP3's required path is offline.
        return None
