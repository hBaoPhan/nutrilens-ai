# ai-service/app/chatbot/vector_store.py
"""
Vector Store & Knowledge Retriever Engine (v2) for AR-NutriLens RAG Chatbot.
- Dual-token Vietnamese indexing (original diacritics + accent-folded ASCII + synonym expansion)
  so unaccented mobile queries ("bun bo hue", "benh gut", "mo mau") achieve high recall.
- Thread-safe dynamic live-catalog synchronization so Admin Discovery Flywheel dishes
  approved into MySQL are indexed immediately into TF-IDF retrieval.
"""
import re
import math
import logging
import threading
import unicodedata
from typing import List, Dict, Any, Optional, Tuple
from app.chatbot.knowledge_corpus import (
    CANONICAL_FOODS_DATA,
    CLINICAL_GUIDELINES,
    EVIDENCE_BASED_TIPS,
    SYSTEM_FAQ,
    VIETNAMESE_SYNONYM_MAP,
)

logger = logging.getLogger("nutrilens-ai")


def strip_vietnamese_accents(text: str) -> str:
    """Folds Vietnamese diacritics to plain ASCII lowercase (including đ/Đ -> d)."""
    if not text:
        return ""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


class KnowledgeChunk:
    def __init__(self, chunk_id: str, title: str, category: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        self.chunk_id = chunk_id
        self.title = title
        self.category = category
        self.content = content
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "title": self.title,
            "category": self.category,
            "content": self.content,
            "metadata": self.metadata,
        }


class NutritionVectorRetriever:
    """
    In-memory hybrid TF-IDF + N-gram semantic retriever with dual-token Vietnamese
    accent-insensitive matching and live DB catalog synchronization (<5ms query).
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.chunks: List[KnowledgeChunk] = []
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_vectors: List[Dict[str, float]] = []
        self._live_catalog_signature: Optional[str] = None
        self._base_chunks: List[KnowledgeChunk] = []
        self._build_corpus_chunks()
        self._index_chunks()
        logger.info(f"📚 NutritionVectorRetriever v2 initialized with {len(self.chunks)} knowledge chunks.")

    def _build_corpus_chunks(self):
        """Compiles static knowledge corpus into indexable semantic chunks."""
        base: List[KnowledgeChunk] = []

        # 1. Canonical Food Items (58 classes)
        for code, data in CANONICAL_FOODS_DATA.items():
            serving_kcal = (data["caloriesPer100g"] * data["servingWeightG"]) / 100.0
            serving_p = (data["proteinPer100g"] * data["servingWeightG"]) / 100.0
            serving_c = (data["carbsPer100g"] * data["servingWeightG"]) / 100.0
            serving_f = (data["fatPer100g"] * data["servingWeightG"]) / 100.0

            content = (
                f"Món ăn: {data['displayName']} (Mã hệ thống: {code}).\n"
                f"Phân loại bữa: {data['category']}. Khối lượng khẩu phần chuẩn: {data['servingWeightG']:.0f}g.\n"
                f"Chỉ số dinh dưỡng trên 100g: {data['caloriesPer100g']} kcal, {data['proteinPer100g']}g protein, "
                f"{data['carbsPer100g']}g carbs, {data['fatPer100g']}g fat. Chỉ số đường huyết (GI): {data['glycemicIndex']}.\n"
                f"Giá trị dinh dưỡng cả khẩu phần ({data['servingWeightG']:.0f}g): ~{serving_kcal:.0f} kcal, "
                f"{serving_p:.1f}g protein, {serving_c:.1f}g carbs, {serving_f:.1f}g chất béo.\n"
                f"Mô tả: {data['description']}\n"
                f"Ưu điểm sức khỏe: {data['pros']}\n"
                f"Nhược điểm cần lưu ý: {data['cons']}\n"
                f"Khuyến nghị lâm sàng: {data['suitability']}"
            )
            base.append(
                KnowledgeChunk(
                    chunk_id=f"FOOD_{code}",
                    title=data["displayName"],
                    category="FOOD_PROFILE",
                    content=content,
                    metadata={"foodCode": code, "category": data["category"], "calories": serving_kcal},
                )
            )

        # 2. Clinical Dietary Guidelines (includes all 5 chronic diseases + 3 fitness goals)
        for guide_key, guide_data in CLINICAL_GUIDELINES.items():
            rules_str = "\n- " + "\n- ".join(guide_data["keyRules"])
            content = f"Hướng dẫn lâm sàng: {guide_data['title']}.\nCác nguyên tắc cốt lõi:{rules_str}"
            base.append(
                KnowledgeChunk(
                    chunk_id=f"GUIDE_{guide_key}",
                    title=guide_data["title"],
                    category="CLINICAL_GUIDELINE",
                    content=content,
                    metadata={"condition": guide_key},
                )
            )

        # 3. Evidence-based Nutrition Tips
        for tip in EVIDENCE_BASED_TIPS:
            content = f"Mẹo dinh dưỡng khoa học: {tip['title']}.\nNội dung: {tip['content']}"
            base.append(
                KnowledgeChunk(
                    chunk_id=tip["id"],
                    title=tip["title"],
                    category="NUTRITION_TIP",
                    content=content,
                    metadata={"tipId": tip["id"]},
                )
            )

        # 4. AR-NutriLens FAQ
        for idx, faq in enumerate(SYSTEM_FAQ, start=1):
            content = f"Câu hỏi hệ thống AR-NutriLens: {faq['question']}\nTrả lời chuyên môn: {faq['answer']}"
            base.append(
                KnowledgeChunk(
                    chunk_id=f"FAQ_{idx}",
                    title=faq["question"],
                    category="SYSTEM_FAQ",
                    content=content,
                    metadata={"faqIndex": idx},
                )
            )

        self._base_chunks = base
        self.chunks = list(base)

    def sync_live_catalog(
        self,
        live_foods: List[Dict[str, Any]],
        version_token: Optional[str] = None,
    ) -> int:
        """
        Merges newly approved live DB foods (e.g. from Admin Discovery Flywheel)
        into the in-memory TF-IDF index when catalog contents/version change.
        Returns the number of dynamic chunks added.
        """
        if not live_foods:
            return 0

        existing_codes = set(CANONICAL_FOODS_DATA.keys())
        dynamic_items: List[Dict[str, Any]] = []
        for item in live_foods:
            code = str(item.get("foodCode") or "").strip().upper()
            if not code or code in existing_codes:
                continue
            dynamic_items.append(item)

        sig_parts = [version_token or ""] + sorted(
            f"{str(it.get('foodCode', '')).upper()}:{it.get('displayName', '')}:{it.get('servingKcal', '')}"
            for it in dynamic_items
        )
        signature = "|".join(sig_parts)

        with self._lock:
            if signature == self._live_catalog_signature:
                return len(dynamic_items)

            extra_chunks: List[KnowledgeChunk] = []
            for item in dynamic_items:
                code = str(item.get("foodCode") or "").strip().upper()
                name = str(item.get("displayName") or code).strip()
                category = str(item.get("category") or "Meal")
                serving_g = float(item.get("servingWeightG") or 100.0)
                serving_kcal = float(item.get("servingKcal") or 0.0)
                serving_p = float(item.get("servingProteinG") or 0.0)
                allergen_tags = item.get("allergenTags") or ""
                condition_risks = item.get("conditionRisks") or ""
                risk_note = f"Lưu ý bệnh lý: {condition_risks}. " if condition_risks else ""
                allergy_note = f"Thành phần có thể gây dị ứng: {allergen_tags}." if allergen_tags else "Không có cảnh báo dị ứng đặc biệt."
                content = (
                    f"Món ăn trong cơ sở dữ liệu NutriLens: {name} (Mã hệ thống: {code}).\n"
                    f"Phân loại bữa: {category}. Khẩu phần chuẩn: {serving_g:.0f}g.\n"
                    f"Giá trị dinh dưỡng khẩu phần chuẩn: ~{serving_kcal:.0f} kcal, {serving_p:.1f}g protein.\n"
                    f"{risk_note}{allergy_note}"
                )
                extra_chunks.append(
                    KnowledgeChunk(
                        chunk_id=f"FOOD_{code}",
                        title=name,
                        category="FOOD_PROFILE",
                        content=content,
                        metadata={"foodCode": code, "category": category, "calories": serving_kcal, "dynamic": True},
                    )
                )

            self.chunks = list(self._base_chunks) + extra_chunks
            self._index_chunks()
            self._live_catalog_signature = signature
            if extra_chunks:
                logger.info(f"🔄 Synced {len(extra_chunks)} dynamic DB food chunk(s) into NutritionVectorRetriever (total={len(self.chunks)}).")
            return len(extra_chunks)

    @staticmethod
    def _tokenize(text: str, expand_synonyms: bool = False) -> List[str]:
        """
        Dual-token Vietnamese tokenizer:
        1. Preserves original diacritic unigrams & bigrams (high precision).
        2. Adds accent-folded ASCII unigrams & bigrams prefixed with `f:` (high recall for unaccented typing).
        3. Optionally expands Vietnamese nutrition synonyms for query tokens.
        """
        text_clean = (text or "").lower()
        words = re.findall(r"[\w\u00C0-\u1EF9]+", text_clean)
        folded_text = strip_vietnamese_accents(text_clean)
        folded_words = re.findall(r"[a-z0-9]+", folded_text)

        tokens: List[str] = list(words)
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]}_{words[i + 1]}")

        # Accent-folded channel
        folded_bigrams: List[str] = []
        for fw in folded_words:
            tokens.append(f"f:{fw}")
        for i in range(len(folded_words) - 1):
            bg = f"{folded_words[i]}_{folded_words[i + 1]}"
            folded_bigrams.append(bg)
            tokens.append(f"f:{bg}")

        if expand_synonyms:
            for key in list(folded_words) + folded_bigrams:
                syns = VIETNAMESE_SYNONYM_MAP.get(key)
                if syns:
                    for s in syns:
                        tokens.append(f"f:{s}")
                        for part in s.split("_"):
                            tokens.append(f"f:{part}")

        return tokens

    def _index_chunks(self):
        """Builds normalized TF-IDF inverted index across all chunks."""
        doc_count = len(self.chunks)
        df: Dict[str, int] = {}
        tf_list: List[Dict[str, int]] = []

        for chunk in self.chunks:
            full_text = f"{chunk.title} {chunk.title} {chunk.content}"
            tokens = self._tokenize(full_text, expand_synonyms=False)
            counts: Dict[str, int] = {}
            for t in tokens:
                counts[t] = counts.get(t, 0) + 1
            tf_list.append(counts)

            for unique_t in counts.keys():
                df[unique_t] = df.get(unique_t, 0) + 1

        self.idf = {t: math.log((doc_count + 1) / (freq + 1)) + 1.0 for t, freq in df.items()}

        doc_vectors: List[Dict[str, float]] = []
        for counts in tf_list:
            vec: Dict[str, float] = {}
            norm_sq = 0.0
            for t, count in counts.items():
                w = (1.0 + math.log(count)) * self.idf.get(t, 1.0)
                vec[t] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            doc_vectors.append({t: w / norm for t, w in vec.items()})

        self.doc_vectors = doc_vectors

    def retrieve(self, query: str, top_k: int = 3, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieves top-K most semantically relevant knowledge chunks for a query (accent-insensitive)."""
        q_tokens = self._tokenize(query, expand_synonyms=True)
        if not q_tokens:
            return []

        with self._lock:
            chunks_snapshot = list(self.chunks)
            doc_vectors_snapshot = list(self.doc_vectors)
            idf_snapshot = dict(self.idf)

        q_counts: Dict[str, int] = {}
        for t in q_tokens:
            q_counts[t] = q_counts.get(t, 0) + 1

        q_vec: Dict[str, float] = {}
        q_norm_sq = 0.0
        for t, count in q_counts.items():
            if t in idf_snapshot:
                w = (1.0 + math.log(count)) * idf_snapshot[t]
                q_vec[t] = w
                q_norm_sq += w * w

        q_norm = math.sqrt(q_norm_sq) if q_norm_sq > 0 else 1.0
        normalized_q_vec = {t: w / q_norm for t, w in q_vec.items()}

        # Accent-folded keyword & condition guideline boosting (covers all 5 chronic conditions + goals)
        q_folded = strip_vietnamese_accents(query)
        q_folded_words = [w for w in re.findall(r"[a-z0-9]+", q_folded) if len(w) >= 2]

        condition_map: List[Tuple[str, str]] = [
            ("gut", "GOUT"),
            ("gout", "GOUT"),
            ("acid uric", "GOUT"),
            ("tieu duong", "DIABETES"),
            ("dai thao duong", "DIABETES"),
            ("duong huyet", "DIABETES"),
            ("huyet ap", "HYPERTENSION"),
            ("tim mach", "HYPERTENSION"),
            ("mo mau", "DYSLIPIDEMIA"),
            ("cholesterol", "DYSLIPIDEMIA"),
            ("lipid", "DYSLIPIDEMIA"),
            ("da day", "GASTRITIS"),
            ("trao nguoc", "GASTRITIS"),
            ("bao tu", "GASTRITIS"),
            ("giam can", "LOSE_WEIGHT"),
            ("giam mo", "LOSE_WEIGHT"),
            ("tham hut", "LOSE_WEIGHT"),
            ("tang co", "GAIN_MUSCLE"),
            ("the hinh", "GAIN_MUSCLE"),
            ("duy tri", "MAINTAIN"),
        ]

        scored_results = []
        for idx, doc_vec in enumerate(doc_vectors_snapshot):
            chunk = chunks_snapshot[idx]
            if category_filter and chunk.category != category_filter:
                continue

            score = 0.0
            for t, q_w in normalized_q_vec.items():
                if t in doc_vec:
                    score += q_w * doc_vec[t]

            # Accent-insensitive title match boost
            title_folded = strip_vietnamese_accents(chunk.title)
            title_hits = 0
            for w in q_folded_words:
                if len(w) > 2 and w in title_folded:
                    title_hits += 1
            if title_hits:
                score += min(0.55, title_hits * 0.18)

            # Clinical condition guideline boost (works with or without accents)
            if chunk.category == "CLINICAL_GUIDELINE":
                chunk_cond = chunk.metadata.get("condition")
                for kw, cond in condition_map:
                    if kw in q_folded and chunk_cond == cond:
                        score += 0.45
                        break

            if score > 0.02:
                scored_results.append({
                    "score": round(score, 4),
                    "chunk": chunk.to_dict(),
                })

        scored_results.sort(key=lambda x: x["score"], reverse=True)
        return scored_results[:top_k]


# Singleton instance
retriever = NutritionVectorRetriever()
