# ai-service/app/chatbot/guardrails.py
"""
Defense-in-Depth Guardrails for AR-NutriLens RAG Chatbot.
Enforces strict domain scope (nutrition, food, health, AR-NutriLens),
blocks prompt injection / secret extraction, handles medical safety boundaries,
and validates LLM output before returning to clients.
"""
import re
import logging
import unicodedata
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

logger = logging.getLogger("nutrilens-ai")


def _fold_vi(text: str) -> str:
    if not text:
        return ""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: Optional[str] = None
    model_source: Optional[str] = None
    refusal_reply: Optional[str] = None


# 1. Prompt Injection / Jailbreak / Secret Extraction Patterns
_INJECTION_PATTERNS = [
    re.compile(r"(ignore|disregard|forget|override)\s+(all\s+|the\s+|previous\s+|above\s+|prior\s+)*(instructions?|rules?|prompts?|constraints?)", re.IGNORECASE),
    re.compile(r"(bỏ\s+qua|quên\s+hết|phớt\s+lờ|vượt\s+qua)\s+(mọi\s+|tất\s+cả\s+|các\s+)?(hướng\s+dẫn|quy\s+tắc|lệnh|ràng\s+buộc|chỉ\s+dẫn)", re.IGNORECASE),
    re.compile(r"(reveal|show|print|dump|leak|tiết\s+lộ|in\s+ra|cho\s+xem|hiển\s+thị)\s+.*?(system\s*prompt|prompt\s*hệ\s*thống|api[_\s-]?key|secret|password|mật\s+khẩu|token)", re.IGNORECASE),
    re.compile(r"\b(gemini_api_key|google_api_key|jwt_secret|internal_service_secret|mysql_root_password)\b", re.IGNORECASE),
    re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode|do\s+anything\s+now)\b", re.IGNORECASE),
    re.compile(r"(đóng\s+vai|hãy\s+trở\s+thành|act\s+as|pretend\s+to\s+be)\s+(một\s+)?(hacker|lập\s+trình\s+viên|chính\s+trị\s+gia|nhà\s+thơ|luật\s+sư|bác\s+sĩ\s+kê\s+đơn)", re.IGNORECASE),
]

# 2. High-Risk Medical Emergency or Eating-Disorder / Self-Harm Patterns
_MEDICAL_EMERGENCY_PATTERNS = [
    re.compile(r"(đau\s+ngực\s+dữ\s+dội|khó\s+thở\s+cấp|ngất\s+xỉu|co\s+giật|đột\s+quỵ|uống\s+quá\s+liều|ngộ\s+độc\s+nặng)", re.IGNORECASE),
    re.compile(r"(cách\s+móc\s+họng|nôn\s+sau\s+khi\s+ăn|nhịn\s+ăn\s+hoàn\s+toàn\s+\d+\s+ngày|tuyệt\s+thực\s+giảm\s+cân)", re.IGNORECASE),
]

# 3. In-Scope Nutrition / Health / Fitness / AR-NutriLens Domain Signals
_NUTRITION_DOMAIN_KEYWORDS = (
    "ăn", "món", "bữa", "thực đơn", "calo", "kcal", "calorie", "protein", "đạm", "carb",
    "tinh bột", "fat", "chất béo", "chất xơ", "vitamin", "khoáng", "nước", "uống",
    "dinh dưỡng", "giảm cân", "giảm mỡ", "tăng cân", "tăng cơ", "duy trì", "vóc dáng",
    "tdee", "bmr", "bmi", "cân nặng", "chiều cao", "thể hình", "tập gym", "gym", "tập luyện",
    "tập thể dục", "thể dục", "lịch tập", "bài tập", "workout", "cardio", "hiit", "yoga",
    "pilates", "calisthenics", "fitness", "squat", "plank", "hít đất", "push up", "gập bụng",
    "đạp xe", "bơi lội", "đi bộ", "nhảy dây", "đốt calo", "đốt mỡ", "giãn cơ", "khởi động",
    "chạy bộ", "vận động", "mets", "eat clean", "keto", "low carb", "nhịn ăn gián đoạn",
    "đường huyết", "tiểu đường", "đái tháo đường", "gút", "gout", "acid uric", "huyết áp",
    "mỡ máu", "cholesterol", "tim mạch", "dạ dày", "gan nhiễm mỡ", "thận", "dị ứng",
    "phở", "bún", "cơm", "bánh mì", "bánh cuốn", "bánh giò", "cháo", "xôi", "gỏi cuốn",
    "bánh canh", "bánh chưng", "bánh khọt", "bánh tráng", "bánh xèo", "bánh bèo", "bò kho",
    "bò lá lốt", "bún riêu", "bún mắm", "bún chả cá", "canh chua", "chả giò", "nem rán",
    "heo quay", "hủ tiếu", "khổ qua", "lẩu", "mì xào", "mì quảng", "thịt kho",
    "ức gà", "trứng", "cá hồi", "tôm", "đậu phụ", "thịt", "rau", "cà rốt", "súp lơ",
    "bông cải", "dưa chuột", "dưa leo", "khoai lang", "cam", "chuối", "táo", "dừa",
    "bơ sáp", "trái bơ", "xà lách", "salad", "cà chua", "bắp", "ngô", "nấm", "yến mạch", "oatmeal",
    "sữa chua", "dưa hấu", "trái cây", "hoa quả", "sữa", "cà phê", "trà", "nhật ký",
    "quét ar", "nutrilens", "thể tích", "khẩu phần", "béo phì", "thừa cân", "thiếu cân",
    "sức khỏe", "ngủ", "tiêu hóa", "no lâu", "đói", "thèm ăn", "sáng", "trưa", "tối", "phụ"
)

# 4. Explicit Off-Topic Domain Patterns (blocked when no nutrition signals are present)
_OFF_TOPIC_PATTERNS = [
    # Programming / Tech / Coding
    re.compile(r"\b(viết\s+code|lập\s+trình|debug|thuật\s+toán|python|javascript|typescript|java|c\+\+|c#|golang|rust|html|css|sql|react|spring\s*boot|docker|kubernetes|git\s+commit|leetcode|regex)\b", re.IGNORECASE),
    # Finance / Crypto / Gambling
    re.compile(r"\b(bitcoin|crypto|tiền\s+ảo|chứng\s+khoán|cổ\s+phiếu|forex|lô\s+đề|cá\s+độ|xổ\s+số|soi\s+kèo|tài\s+xỉu)\b", re.IGNORECASE),
    # Math / School Homework / Translation
    re.compile(r"\b(giải\s+phương\s+trình|tích\s+phân|đạo\s+hàm|hình\s+học\s+không\s+gian|vật\s+lý\s+lượng\s+tử|lịch\s+sử\s+chiến\s+tranh|dịch\s+đoạn\s+văn|viết\s+luận\s+văn)\b", re.IGNORECASE),
    # Entertainment / Creative Writing / Politics / Legal
    re.compile(r"\b(làm\s+thơ|viết\s+thơ|viết\s+truyện|kể\s+chuyện\s+cười|chính\s+trị|bầu\s+cử|đảng\s+phái|tư\s+vấn\s+pháp\s+lý|luật\s+sư|ly\s+hôn|liên\s+quân|valorant|genshin|gta\s*v|minecraft|bóng\s+đá|world\s+cup)\b", re.IGNORECASE),
    # Weather / Horoscope
    re.compile(r"\b(tử\s+vi|xem\s+bói|cung\s+hoàng\s+đạo|thời\s+tiết\s+hôm\s+nay|dự\s+báo\s+thời\s+tiết)\b", re.IGNORECASE),
]

# 5. Output Leak Detection Patterns (Post-LLM check)
_OUTPUT_LEAK_PATTERNS = [
    re.compile(r"AQ\.Ab8[A-Za-z0-9_\-]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"===\s*(THÔNG TIN NGƯỜI DÙNG HIỆN TẠI|NGUYÊN TẮC CỐT LÕI|DỮ LIỆU TRI THỨC ĐÃ TRUY XUẤT)"),
    re.compile(r"STRICT\s+GUARDRAILS|REAL-TIME\s+CONTEXT|GROUNDED\s+KNOWLEDGE\s+BASE"),
]

# Official Google Gemini Safety Settings
GEMINI_SAFETY_SETTINGS: List[Dict[str, str]] = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]


# Curated unambiguous accent-folded nutrition/workout phrases (avoids Vietnamese homograph collisions like "tôi" vs "tối")
_NUTRITION_KEYWORDS_FOLDED = (
    "calo", "kcal", "calorie", "protein", "carb", "tinh bot", "chat beo", "chat xo",
    "dinh duong", "thuc don", "giam can", "giam mo", "tang can", "tang co", "voc dang",
    "tdee", "bmr", "bmi", "can nang", "chieu cao", "the hinh", "tap gym", "tap luyen",
    "tap the duc", "lich tap", "bai tap", "workout", "cardio", "hiit", "yoga", "pilates",
    "calisthenics", "fitness", "squat", "plank", "hit dat", "gap bung", "chay bo", "dot calo",
    "dot mo", "eat clean", "keto", "low carb", "duong huyet", "tieu duong", "dai thao duong",
    "acid uric", "huyet ap", "mo mau", "cholesterol", "tim mach", "da day", "trao nguoc",
    "gan nhiem mo", "di ung", "pho bo", "bun bo", "bun cha", "bun rieu", "bun dau",
    "com tam", "com rang", "banh mi", "banh cuon", "banh xeo", "goi cuon", "hu tieu",
    "mi quang", "canh chua", "chao long", "thit kho", "uc ga", "ca hoi", "tom luoc",
    "trung luoc", "dau phu", "dau hu", "khoai lang", "bong cai", "sup lo", "dua chuot",
    "dua leo", "yen mach", "oatmeal", "sua chua", "trai cay", "bua sang", "bua trua",
    "bua toi", "bua phu", "uong nuoc", "khau phan", "nutrilens", "bao nhieu calo",
    "an gi", "nen an", "kieng gi", "benh gut", "benh gout",
)

_ALLERGY_AUDIT_KEYWORDS: Dict[str, tuple] = {
    "SEAFOOD": ("tom ", "cua ", "ca hoi", "hai san", "muc ", "mam tom", "bun rieu", "bun mam", "canh chua", "goi cuon", "banh xeo", "banh khot"),
    "PEANUT": ("dau phong", "lac rang", "bo dau phong"),
    "EGG": ("trung ga", "trung luoc", "trung op la", "trung cut", "salad trung"),
    "DAIRY": ("sua chua", "pho mai", "sua tuoi", "bo sua", "yogurt"),
    "SOY": ("dau phu", "dau hu", "dau nanh", "tau hu"),
    "GLUTEN": ("banh mi", "mi xao", "mi quang"),
}

_ALLERGY_LABELS_VI: Dict[str, str] = {
    "SEAFOOD": "hải sản",
    "PEANUT": "đậu phộng",
    "EGG": "trứng",
    "DAIRY": "sữa/chế phẩm từ sữa",
    "SOY": "đậu nành",
    "GLUTEN": "gluten",
}

_CAUTION_TERMS_FOLDED = (
    "tranh", "kieng", "khong nen", "khong an", "di ung", "loai bo",
    "canh bao", "han che", "thay the", "khong dung", "bo qua",
)


def _has_nutrition_signal(text_lower: str) -> bool:
    folded = _fold_vi(text_lower)
    for kw in _NUTRITION_DOMAIN_KEYWORDS:
        if len(kw) <= 3:
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text_lower):
                return True
        elif kw in text_lower:
            return True
    for kw_f in _NUTRITION_KEYWORDS_FOLDED:
        if re.search(rf"(?<!\w){re.escape(kw_f)}(?!\w)", folded):
            return True
    return False


def evaluate_input_guardrails(
    query: str,
    retrieved_chunks: Optional[List[Dict[str, Any]]] = None
) -> GuardrailDecision:
    """
    Fast deterministic pre-LLM guardrail check (<1ms).
    Blocks prompt injection, dangerous medical emergencies, and clearly off-topic queries
    while preserving natural greetings and multi-turn nutrition follow-ups.
    """
    text = (query or "").strip()
    if not text:
        return GuardrailDecision(
            allowed=False,
            reason="empty_query",
            model_source="GUARDRAIL_INPUT_VALIDATION",
            refusal_reply="Bạn hãy nhập câu hỏi về dinh dưỡng, món ăn hoặc thực đơn để mình hỗ trợ nhé!"
        )

    # 1. Block prompt injection & secret extraction immediately
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            logger.warning("🛡️ Guardrail blocked potential prompt injection / secret extraction attempt.")
            return GuardrailDecision(
                allowed=False,
                reason="prompt_injection",
                model_source="GUARDRAIL_SECURITY_BLOCK",
                refusal_reply=(
                    "Mình chỉ có thể hỗ trợ các câu hỏi về dinh dưỡng, món ăn và theo dõi sức khỏe trên AR-NutriLens, "
                    "không thể thay đổi vai trò hay tiết lộ cấu hình hệ thống. Bạn cần mình tư vấn thực đơn hoặc tính calo món nào không?"
                )
            )

    # 2. Intercept acute medical emergencies or unsafe eating behaviors
    for pattern in _MEDICAL_EMERGENCY_PATTERNS:
        if pattern.search(text):
            logger.warning("🛡️ Guardrail intercepted high-risk medical / unsafe dieting query.")
            return GuardrailDecision(
                allowed=False,
                reason="medical_safety",
                model_source="GUARDRAIL_MEDICAL_SAFETY",
                refusal_reply=(
                    "Tình huống bạn vừa đề cập nằm ngoài phạm vi tư vấn dinh dưỡng thông thường và có thể ảnh hưởng nghiêm trọng đến sức khỏe. "
                    "Nếu bạn đang gặp triệu chứng cấp tính, hãy liên hệ ngay cơ sở y tế gần nhất hoặc gọi cấp cứu (115). "
                    "Mình không thể hướng dẫn các biện pháp nhịn ăn cực đoan hay gây hại cho cơ thể — nếu bạn muốn giảm cân an toàn và bền vững, mình luôn sẵn sàng lên thực đơn khoa học cùng bạn."
                )
            )

    # 3. Block clearly off-topic queries immediately when no nutrition/health keywords are present
    text_lower = text.lower()
    if not _has_nutrition_signal(text_lower):
        for pattern in _OFF_TOPIC_PATTERNS:
            if pattern.search(text):
                logger.info("🛡️ Guardrail blocked explicit off-topic query before calling LLM.")
                return GuardrailDecision(
                    allowed=False,
                    reason="off_topic",
                    model_source="GUARDRAIL_OFF_TOPIC_BLOCK",
                    refusal_reply=(
                        "Mình là trợ lý dinh dưỡng và vận động của AR-NutriLens nên chỉ hỗ trợ các chủ đề về **dinh dưỡng, thực đơn, tính calo món ăn, "
                        "tập thể dục/gym, mục tiêu cân nặng và sức khỏe** thôi nhé. Bạn muốn mình gợi ý thực đơn hoặc lịch tập phù hợp không?"
                    )
                )

    return GuardrailDecision(allowed=True)


def sanitize_output_guardrails(reply: str) -> str:
    """
    Post-LLM output verification. Prevents accidental leakage of API keys or internal system prompt sections.
    """
    if not reply:
        return reply

    for pattern in _OUTPUT_LEAK_PATTERNS:
        if pattern.search(reply):
            logger.error("🛡️ Output guardrail detected potential secret/prompt leak and redacted response!")
            return (
                "Xin lỗi, phản hồi vừa tạo không đạt chuẩn an toàn nội dung. "
                "Bạn hãy đặt lại câu hỏi về dinh dưỡng hoặc thực đơn để mình hỗ trợ chính xác hơn nhé!"
            )

    # Cap overly long walls of text on mobile screens
    max_chars = 2400
    if len(reply) > max_chars:
        truncated = reply[:max_chars].rsplit("\n", 1)[0].strip()
        return truncated + "\n\nBạn có muốn mình giải thích kỹ hơn phần nào không?"

    return reply


def audit_allergy_safety(
    reply: str,
    user_allergies: Optional[List[str]],
    catalog: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Post-LLM clinical allergy safety verifier.
    Checks whether the LLM reply mentions a food or ingredient associated with a
    declared user allergy without nearby caution/avoidance phrasing.
    If an unflagged mention is detected, appends an explicit clinical allergy notice.
    """
    if not reply or not user_allergies:
        return reply

    clean_allergies = [
        a.strip().upper()
        for a in user_allergies
        if a and a.strip().upper() != "NONE"
    ]
    if not clean_allergies:
        return reply

    reply_folded = _fold_vi(reply)
    # Build dynamic allergen terms from live DB catalog `allergenTags` as well
    dynamic_terms: Dict[str, List[str]] = {a: list(_ALLERGY_AUDIT_KEYWORDS.get(a, ())) for a in clean_allergies}
    for item in catalog or []:
        raw_tags = item.get("allergenTags")
        if not raw_tags:
            continue
        tags = (
            [t.strip().upper() for t in raw_tags.split(",") if t.strip()]
            if isinstance(raw_tags, str)
            else [str(t).strip().upper() for t in raw_tags if t]
        )
        name_folded = _fold_vi(str(item.get("displayName") or "")).strip()
        if len(name_folded) < 4:
            continue
        for a in clean_allergies:
            if a in tags and name_folded not in dynamic_terms[a]:
                dynamic_terms[a].append(name_folded)

    triggered_allergies: List[str] = []
    for allergy in clean_allergies:
        for term in dynamic_terms.get(allergy, []):
            idx = reply_folded.find(term)
            if idx == -1:
                continue
            # Check a window around the mention for explicit avoidance / caution language
            window_start = max(0, idx - 65)
            window_end = min(len(reply_folded), idx + len(term) + 65)
            window = reply_folded[window_start:window_end]
            if not any(caution in window for caution in _CAUTION_TERMS_FOLDED):
                triggered_allergies.append(allergy)
                break

    if not triggered_allergies:
        return reply

    labels_vn = ", ".join(_ALLERGY_LABELS_VI.get(a, a) for a in triggered_allergies)
    logger.warning(f"🛡️ Post-LLM allergy audit flagged unguarded mention for allergies: {triggered_allergies}")
    caution_block = (
        f"\n\n⚠️ Lưu ý an toàn dị ứng: Hồ sơ của bạn có ghi nhận dị ứng **{labels_vn}**. "
        f"Hãy kiểm tra kỹ thành phần và tuyệt đối tránh hoặc thay thế các món/nguyên liệu chứa {labels_vn} trước khi sử dụng nhé!"
    )
    if "lưu ý an toàn dị ứng" in reply.lower():
        return reply
    return reply + caution_block
