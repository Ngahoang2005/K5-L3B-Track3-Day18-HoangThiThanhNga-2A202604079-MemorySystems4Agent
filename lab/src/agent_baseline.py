from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A with in-memory history isolated by thread.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a deterministic offline response and update token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        # CP2 yêu cầu hoạt động offline ổn định; live mode là phần bonus.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        # Return cumulative user + assistant tokens for this thread.
        state = self.sessions.get(thread_id)
        return state.token_usage if state else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        # Count the complete conversation context processed on each turn.
        state = self.sessions.get(thread_id)
        return state.prompt_tokens_processed if state else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Handle one turn without calling a model or persistent storage.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        state = self.sessions.setdefault(thread_id, SessionState())

        # Đưa tin nhắn hiện tại vào lịch sử trước khi tạo câu trả lời để agent
        # có thể dùng toàn bộ nội dung trong cùng thread.
        state.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in state.messages)

        facts: dict[str, str] = {}
        for item in state.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))

        lowered = message.casefold()
        if facts and any(word in lowered for word in ("?", "gì", "đâu", "nhắc lại", "cho biết")):
            # Trả lời bằng các fact được học trong thread hiện tại. Vì sessions
            # chỉ nằm trong RAM và khóa theo thread, thread mới sẽ không thấy chúng.
            requested = []
            if any(word in lowered for word in ("tên", "ai")) and "name" in facts:
                requested.append(f"Tên của bạn là {facts['name']}.")
            if any(word in lowered for word in ("ở đâu", "sống", "nơi")) and "location" in facts:
                requested.append(f"Bạn đang ở {facts['location']}.")
            if any(word in lowered for word in ("nghề", "làm gì", "công việc")) and "profession" in facts:
                requested.append(f"Nghề nghiệp của bạn là {facts['profession']}.")
            if not requested:
                requested = [f"{PROFILE_FIELDS[key]}: {value}." for key, value in facts.items()]
            response = " ".join(requested)
        else:
            response = "Mình đã ghi nhận thông tin bạn vừa chia sẻ."

        state.messages.append({"role": "assistant", "content": response})
        state.token_usage += estimate_tokens(message) + estimate_tokens(response)
        state.prompt_tokens_processed += prompt_tokens
        return {"response": response, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        # Không bật live model trong CP2; phần này dành cho bonus tùy chọn.
        return None
