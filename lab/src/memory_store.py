"""CP1 — memory_store.py

Bao gồm:
- estimate_tokens: bộ đếm token ổn định, dùng chung cho cả 2 agent
- UserProfileStore: CRUD hồ sơ User.md an toàn (chặn path traversal, tách user)
- extract_profile_updates: trích fact ổn định, xử lý correction, lọc nhiễu
- summarize_messages: nén lịch sử cũ thành summary ngắn hơn bản gốc
- CompactMemoryManager: compact theo ngưỡng, giữ recent messages, counter đúng
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences


PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}
# ---------------------------------------------------------------------------
# Token estimator — dùng chung, ổn định
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Ước lượng token = len/4; rỗng → 0; có nội dung → >= 1.

    Contract C1 yêu cầu: 0 cho chuỗi rỗng, số nguyên dương cho chuỗi có nội dung,
    và không đổi cách đếm giữa các agent. Cả 2 agent đều gọi hàm này.
    """
    if not text:
        return 0
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped) // 4)


# ---------------------------------------------------------------------------
# UserProfileStore — CRUD + path safety
# ---------------------------------------------------------------------------

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_\-\.]+$")


def _sanitize_user_id(user_id: str) -> str:
    """Chặn path traversal & tên file không an toàn (contract: ValueError)."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id phải là chuỗi không rỗng")
    uid = user_id.strip()
    if not _USER_ID_RE.match(uid):
        # Ký tự lạ như '/', '\\', khoảng trắng... đều bị chặn
        raise ValueError(f"user_id không an toàn: {user_id!r}")
    if uid.startswith(".") or ".." in uid:
        # '.', '..', '.hidden', 'foo..bar' đều bị từ chối
        raise ValueError(f"user_id không an toàn: {user_id!r}")
    return uid


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        uid = _sanitize_user_id(user_id)
        root = Path(self.root_dir).resolve()
        candidate = (root / uid / "User.md").resolve()
        # Bảo hiểm cuối: candidate phải nằm dưới root
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"user_id thoát khỏi root: {user_id!r}") from exc
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            # User chưa có file → trả default không có fact
            return "# Hồ sơ người dùng\n"
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Thay đúng 1 lần xuất hiện; không thấy → False (contract)."""
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        content = path.read_text(encoding="utf-8")
        if search_text not in content:
            return False
        path.write_text(content.replace(search_text, replacement, 1), encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


# ---------------------------------------------------------------------------
# Fact extraction — bảo thủ, lọc nhiễu, xử lý correction
# ---------------------------------------------------------------------------

# Nhiễu: chuyến đi tạm thời, câu đùa, "chỉ là nơi..." → KHÔNG được ghi đè fact thật
_NOISE_RE = re.compile(
    r"\bđi họp\b|\bcông tác\b|\bhội thảo\b|\bđi du lịch\b|\bđi chơi\b|"
    r"\bđi thăm\b|\bthăm quan\b|\bthăm bạn\b|\bthăm gia đình\b|"
    r"\bnói đùa\b|\bđùa thôi\b|\bchỉ là đùa\b|\bchỉ là nơi\b|\bchỉ là chỗ\b",
    re.IGNORECASE,
)


def _is_noise(sentence: str) -> bool:
    return bool(_NOISE_RE.search(sentence))


PROFESSIONS = [
    "kỹ sư phần mềm", "kỹ sư hệ thống", "kỹ sư", "bác sĩ", "giáo viên",
    "lập trình viên", "đầu bếp trưởng", "đầu bếp", "sinh viên", "giảng viên",
    "luật sư", "kế toán", "nông dân", "công nhân", "nhà văn", "nhà báo",
    "nhạc sĩ", "họa sĩ", "kiến trúc sư", "dược sĩ", "y tá", "quản lý",
    "trưởng phòng", "giám đốc", "thư ký", "nhân viên kinh doanh",
    "nhân viên văn phòng", "nhân viên", "chuyên viên", "phi công",
    "tiếp viên", "thợ may", "thợ mộc", "thợ điện", "thợ xây", "tài xế",
    "shipper", "bảo vệ", "lễ tân", "nhiếp ảnh gia", "đạo diễn",
    "mlops engineer", "backend engineer", "product manager",
]


def _extract_name(sentence: str):
    # Pattern chính: bắt buộc có chữ "tên" (tín hiệu mạnh nhất)
    m = re.search(
        r"\btên\s+(?:của\s+(?:mình|tôi|tớ|em|anh|chị)\s+)?(?:là\s+)?"
        r"([A-Za-zÀ-Ỵ][A-Za-zÀ-ỹ]*(?:\s+[A-Za-zÀ-Ỵ][A-Za-zÀ-ỹ]*){0,3})",
        sentence,
    )
    if m:
        name = m.group(1).strip()
        if name.lower() not in {"gì", "của", "mình", "tôi", "bạn", "ai", "nhỉ", "à"}:
            return ("name", name)

    # Fallback: "mình/tôi là <Tên>" không kèm "tên" — chỉ nhận chữ HOA đầu
    # để tránh nhầm "mình là kỹ sư"
    m2 = re.search(
        r"\b(?:mình|tôi|tớ|em|anh|chị)\s+là\s+"
        r"([A-ZÀ-Ỵ][A-Za-zÀ-ỹ]*(?:\s+[A-ZÀ-Ỵ][A-Za-zÀ-ỹ]*){0,2})\b",
        sentence,
    )
    if m2:
        cand = m2.group(1).strip()
        cl = cand.lower()
        if cl not in {"gì", "của", "mình", "tôi", "bạn", "ai"} and cl not in PROFESSIONS:
            return ("name", cand)
    return None


def _extract_location(sentence: str):
    locs = find_known_locations(sentence)
    if not locs:
        return None
    sl = sentence.lower()

    # "chuyển ..." → đích là địa danh cuối cùng (chuyển từ X đến Y → Y)
    if "chuyển" in sl:
        return ("location", locs[-1][0])

    # "không còn ở X" → X là fact CŨ; địa danh TRƯỚC negation là fact mới
    neg = re.search(r"không còn|không phải|không ở nữa", sl)
    if neg:
        before = [loc for loc in locs if loc[1] < neg.start()]
        if before:
            return ("location", before[-1][0])

    return ("location", locs[0][0])


def _extract_profession(sentence: str):
    sl = sentence.lower()
    sorted_profs = sorted(PROFESSIONS, key=len, reverse=True)
    used = [False] * len(sl)
    mentions: list[tuple[int, str]] = []

    # Ưu tiên nghề dài trước để "kỹ sư phần mềm" không bị "kỹ sư" cắt mất
    for prof in sorted_profs:
        start = 0
        while True:
            idx = sl.find(prof, start)
            if idx == -1:
                break
            end = idx + len(prof)
            if any(used[idx:end]):          # tránh overlap
                start = idx + 1
                continue
            if not (idx == 0 or not sl[idx - 1].isalnum()):
                start = idx + 1
                continue
            if not (end == len(sl) or not sl[end].isalnum()):
                start = idx + 1
                continue
            # Phải có ngữ cảnh nghề nghiệp
            context = sl[max(0, idx - 30):end + 15]
            if any(kw in context for kw in
                   ("làm", "nghề", " là ", "hiện", "giờ", "đang", "công việc")):
                mentions.append((idx, prof))
                for i in range(idx, end):
                    used[i] = True
            start = idx + 1

    if not mentions:
        return None
    mentions.sort()

    # Correction: "không (còn/phải) (làm/là) X" → X là nghề cũ
    neg = re.search(r"không\s+(?:còn\s+|phải\s+)?(?:làm\s+|là\s+)?", sl)
    if neg:
        before = [m for m in mentions if m[0] < neg.start()]
        if before:
            return ("profession", before[-1][1])

    # Mặc định: mention cuối = mới nhất
    return ("profession", mentions[-1][1])


def _extract_response_style(sentence: str):
    m = re.search(r"trả lời\s+([^.,!?\n]{3,40}?)(?:[.,!?\n]|$)", sentence, re.IGNORECASE)
    if m:
        style = m.group(1).strip()
        if style and not style.lower().startswith(
            ("câu hỏi", "giúp", "cho mình", "hộ", "theo", "bằng")
        ):
            return ("response_style", style)
    if re.search(r"(?:dùng|sử dụng)\s+emoji", sentence, re.IGNORECASE):
        return ("response_style", "dùng emoji")
    return None


def _extract_after_prefix(sentence: str, prefixes: list[str], exclude: set[str] | None = None):
    """Lấy phần sau tiền tố, cắt đến dấu câu; loại đuôi tần suất."""
    sl = sentence.lower()
    exclude = exclude or set()
    for prefix in prefixes:
        idx = sl.find(prefix)
        if idx == -1:
            continue
        after = sentence[idx + len(prefix):]
        m = re.match(r"([^.,!?\n]{1,60})", after)
        if not m:
            continue
        value = m.group(1).strip()
        value = re.sub(
            r"\s+(?:nhất|mỗi ngày|hằng ngày|mỗi sáng|mỗi chiều|vào buổi.*)$",
            "", value, flags=re.IGNORECASE,
        ).strip()
        if value and value.lower() not in exclude:
            return value
    return None


def _extract_interests(sentence: str):
    # "thích uống/ăn" phải nhường cho drink/food
    if re.search(r"thích\s+(?:uống|ăn)", sentence, re.IGNORECASE):
        return None
    m = re.search(
        r"(?:quan tâm (?:đến|là)|thích|mối quan tâm (?:là|của mình là))\s+"
        r"([a-zà-ỹ][a-zà-ỹ\s,]{1,79}?)(?:[.,!?\n]|$)",
        sentence, re.IGNORECASE,
    )
    if m:
        value = m.group(1).strip()
        if value:
            return ("interests", value)
    return None


def _extract_drink(sentence: str):
    value = _extract_after_prefix(
        sentence,
        ["thích uống ", "đồ uống yêu thích là ", "đồ uống yêu thích: ",
         "thức uống yêu thích là ", "hay uống "],
        exclude={"thuốc"},
    )
    return ("favorite_drink", value) if value else None


def _extract_food(sentence: str):
    value = _extract_after_prefix(
        sentence,
        ["thích ăn ", "món ăn yêu thích là ", "món ăn yêu thích: ",
         "món yêu thích là ", "hay ăn "],
    )
    return ("favorite_food", value) if value else None


def _extract_pet(sentence: str):
    value = _extract_after_prefix(
        sentence,
        ["nuôi ", "thú cưng là ", "thú cưng của mình là ",
         "có một con ", "có con ", "có chú ", "có bé "],
    )
    return ("pet", value) if value else None


_EXTRACTORS = (
    _extract_name,
    _extract_location,
    _extract_profession,
    _extract_response_style,
    _extract_interests,
    _extract_drink,
    _extract_food,
    _extract_pet,
)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trả về {field: value} từ message.

    Nguyên tắc:
    - Bỏ câu hỏi (kết thúc bằng '?') — contract: không lưu câu hỏi thành fact
    - Bỏ câu nhiễu (đi họp, công tác, câu đùa...) — C6
    - Câu SAU ghi đè câu TRƯỚC (xử lý correction xuyên câu)
    - Trong 1 câu, extractor tự xử lý correction nội câu
    """
    updates: dict[str, str] = {}
    if not message or not isinstance(message, str):
        return updates
    text = normalize_text(message)
    if not text:
        return updates

    for sentence in split_sentences(text):
        if not sentence:
            continue
        if sentence.rstrip().endswith("?"):
            continue
        if _is_noise(sentence):
            continue
        for extractor in _EXTRACTORS:
            result = extractor(sentence)
            if result:
                updates[result[0]] = result[1]
    return updates


# ---------------------------------------------------------------------------
# Summarize — ngắn hơn phần bị thay, vẫn giữ fact
# ---------------------------------------------------------------------------

def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Nén lịch sử cũ: chỉ giữ fact ổn định đã trích được, bỏ nội dung dài."""
    if not messages:
        return ""

    fact_lines: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        updates = extract_profile_updates(msg.get("content", ""))
        for field, label in PROFILE_FIELDS.items():
            if field in updates:
                line = f"{label}: {updates[field]}"
                if line not in fact_lines:
                    fact_lines.append(line)

    if fact_lines:
        # Keep the representation compact enough that a short, stable fact
        # (for example, "Mình tên là Ngọc An.") is not replaced by a marker.
        text = "; ".join(fact_lines[:max_items])
    else:
        text = f"[{len(messages)} tin nhắn cũ đã nén]"

    # Contract C3: summary phải ngắn hơn phần lịch sử thay thế
    original_chars = sum(len(m.get("content", "")) for m in messages)
    if original_chars > 0 and len(text) >= original_chars:
        text = f"[{len(messages)} tin nhắn cũ đã nén]"
    return text


# ---------------------------------------------------------------------------
# CompactMemoryManager — compact theo ngưỡng, giữ recent
# ---------------------------------------------------------------------------

def _empty_thread_state() -> dict[str, object]:
    return {"messages": [], "summary": "", "compactions": 0}


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        st = self.state.setdefault(thread_id, _empty_thread_state())
        st["messages"].append({"role": role, "content": content})
        self._maybe_compact(thread_id)

    def _total_tokens(self, st: dict[str, object]) -> int:
        total = estimate_tokens(str(st.get("summary", "")))
        for msg in st.get("messages", []):
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _maybe_compact(self, thread_id: str) -> None:
        st = self.state[thread_id]
        messages = st["messages"]

        # Không đủ message cũ để nén → threshold chỉ là ngưỡng kích hoạt,
        # không phải trần tuyệt đối (contract: recent vượt ngưỡng thì để yên)
        if len(messages) <= self.keep_messages:
            return
        if self._total_tokens(st) <= self.threshold_tokens:
            return

        split_at = len(messages) - self.keep_messages
        older = messages[:split_at]
        recent = messages[split_at:]

        new_piece = summarize_messages(older)

        # An toàn: nếu summary mới không ngắn hơn phần bị thay → dùng marker
        replaced_chars = sum(len(m.get("content", "")) for m in older)
        if replaced_chars > 0 and len(new_piece) >= replaced_chars:
            new_piece = f"[{len(older)} tin nhắn cũ đã nén]"

        old_summary = st["summary"]
        st["summary"] = f"{old_summary}\n{new_piece}" if old_summary else new_piece
        st["messages"] = recent
        st["compactions"] = int(st["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        st = self.state.get(thread_id)
        if st is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in st["messages"]],
            "summary": st["summary"],
            "compactions": st["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        st = self.state.get(thread_id)
        return int(st["compactions"]) if st else 0
