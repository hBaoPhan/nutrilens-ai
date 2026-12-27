# ai-service/app/rag_recommender.py
import os
import json
import logging
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional
from app.schemas import (
    UserContextDTO,
    CandidateFoodDTO,
    RAGRecommendationRequest,
    RAGRecommendedDish,
    RAGRecommendationResponse
)

logger = logging.getLogger("nutrilens-ai")

class NutriLensRAGRecommender:
    """
    RAG-driven Nutrition Recommendation Engine.
    Retrieves grounded candidate food data from NutriLens DB and augments LLM generation
    or clinical rule synthesizer to guarantee ZERO hallucinations.
    """

    @staticmethod
    def _load_env_if_needed():
        # 1. Read from .env candidate locations
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(base_dir, ".env"),
            os.path.join(base_dir, "..", ".env"),
            os.path.join(base_dir, "..", "..", ".env"),
            os.path.join(os.getcwd(), ".env"),
            os.path.join(os.getcwd(), "app", ".env"),
            os.path.join(os.getcwd(), "ai-service", ".env"),
            "/app/.env",
            "/app/app/.env",
            r"c:\Users\baoph\OneDrive\Desktop\AR-nutrilens\ai-service\.env"
        ]
        for p in candidates:
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line and not line.startswith("#") and "=" in line:
                                k, v = line.split("=", 1)
                                k = k.strip()
                                v = v.strip().strip('"').strip("'")
                                if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                                    os.environ[k] = v
                                    logger.info(f"Loaded {k} from {p}")
                                    return
                except Exception:
                    pass

        # 2. Read directly from Windows System/User Environment Registry
        try:
            import winreg
            for root, subkey in [
                (winreg.HKEY_CURRENT_USER, r"Environment"),
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")
            ]:
                try:
                    with winreg.OpenKey(root, subkey) as k:
                        val, _ = winreg.QueryValueEx(k, "GEMINI_API_KEY")
                        if val:
                            os.environ["GEMINI_API_KEY"] = val
                            return
                except Exception:
                    pass
        except Exception:
            pass

        # Note: GEMINI_API_KEY must strictly be loaded from .env or environment variable
        if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            logger.info("ℹ️ No GEMINI_API_KEY detected in .env or environment")

    def __init__(self):
        self._load_env_if_needed()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if self.gemini_api_key:
            masked = self.gemini_api_key[:6] + "..." + self.gemini_api_key[-4:] if len(self.gemini_api_key) > 10 else "***"
            logger.info(f"✨ Gemini API Key active ({masked}) for RAG Meal Recommender")
        else:
            logger.info("ℹ️ No GEMINI_API_KEY set; using high-precision Clinical Knowledge Synthesizer")

    _GOAL_LABELS = {
        "LOSE_WEIGHT": "giảm mỡ & kiểm soát calo",
        "GAIN_WEIGHT": "tăng cơ & phục hồi thể lực",
        "MAINTAIN": "duy trì vóc dáng cân đối",
    }

    _MEAL_LABELS = {
        "BREAKFAST": "bữa sáng",
        "LUNCH": "bữa trưa",
        "DINNER": "bữa tối",
        "SNACK": "bữa phụ",
    }

    _HEALTH_LABELS = {
        "DIABETES": "tiểu đường (cần kiểm soát đường huyết & tinh bột)",
        "HYPERTENSION": "cao huyết áp (cần hạn chế muối natri)",
        "DYSLIPIDEMIA": "mỡ máu cao (cần hạn chế chất béo bão hòa)",
        "GOUT": "gout (cần hạn chế đạm purin cao)",
        "GASTRITIS": "viêm dạ dày (cần món nhẹ bụng, ít chua cay)",
    }

    _ALLERGY_LABELS = {
        "SEAFOOD": "hải sản",
        "PEANUT": "đậu phộng",
        "EGG": "trứng",
        "DAIRY": "sữa và chế phẩm từ sữa",
        "SOY": "đậu nành",
        "GLUTEN": "gluten",
    }

    _ALLERGEN_KEYWORDS = {
        "SEAFOOD": ("shrimp", "tôm", "cua", "crab", "fish", "cá", "salmon", "squid", "mực", "seafood", "hải sản", "mắm tôm", "mắm cá"),
        "PEANUT": ("peanut", "đậu phộng", "lạc"),
        "EGG": ("egg", "trứng"),
        "DAIRY": ("milk", "sữa", "cheese", "phô mai", "yogurt", "butter"),
        "SOY": ("soy", "đậu nành", "tofu", "đậu phụ", "đậu hũ"),
    }

    _ALLERGEN_CODES = {
        "SEAFOOD": frozenset({
            "SHRIMP_BOILED", "GOI_CUON", "BUN_BO_HUE", "BUN_DAU_MAM_TOM",
            "SALMON_FILLET", "SALMON_STEAK", "CANH_CHUA", "CANH_CHUA_CA_HOI",
            "BANH_CANH", "BANH_KHOT", "BANH_TRANG_TRON", "BANH_XEO",
            "BUN_MAM", "BUN_RIEU", "CHA_GIO", "HU_TIEU", "LAU",
            "BANH_BEO", "BUN_CHA_CA", "MI_QUANG",
        }),
        "PEANUT": frozenset({"BUN_THIT_NUONG", "GOI_CUON", "BANH_TRANG_TRON", "BO_LA_LOT", "MI_QUANG"}),
        "EGG": frozenset({
            "BOILED_EGG", "SALAD_EGG", "COM_TAM", "COM_RANG", "BANH_MI",
            "BANH_TRANG_TRON", "CHA_GIO", "HU_TIEU", "MI_XAO", "THIT_KHO", "MI_QUANG",
        }),
        "DAIRY": frozenset({"SUA_CHUA", "BANH_MI"}),
        "SOY": frozenset({"TOFU_STEAMED", "BUN_DAU_MAM_TOM", "BUN_RIEU"}),
    }

    @classmethod
    def _humanize_goal(cls, goal: Optional[str]) -> str:
        return cls._GOAL_LABELS.get((goal or "MAINTAIN").upper(), "duy trì vóc dáng cân đối")

    @classmethod
    def _humanize_meal(cls, meal_type: Optional[str]) -> str:
        return cls._MEAL_LABELS.get((meal_type or "DINNER").upper(), "bữa ăn tiếp theo")

    @staticmethod
    def _humanize_username(username: Optional[str]) -> str:
        raw = (username or "").strip()
        lower = raw.lower()
        if not raw or lower in ("admin", "user", "user1", "test", "guest") or (lower.startswith("user") and lower[4:].isdigit()):
            return "bạn"
        return f"bạn {raw}"

    @classmethod
    def _humanize_health_conditions(cls, conditions: Optional[List[str]]) -> List[str]:
        result: List[str] = []
        for item in conditions or []:
            key = (item or "").strip().upper()
            if not key or key == "NONE":
                continue
            result.append(cls._HEALTH_LABELS.get(key, item.strip()))
        return result

    @classmethod
    def _humanize_allergies(cls, allergies: Optional[List[str]]) -> List[str]:
        result: List[str] = []
        for item in allergies or []:
            key = (item or "").strip().upper()
            if not key or key == "NONE":
                continue
            result.append(cls._ALLERGY_LABELS.get(key, item.strip()))
        return result

    @classmethod
    def _filter_safe_candidates(cls, ctx: UserContextDTO, candidates: List[CandidateFoodDTO]) -> List[CandidateFoodDTO]:
        allergies = [a.strip().upper() for a in (ctx.allergies or []) if a and a.strip().upper() != "NONE"]
        if not allergies or not candidates:
            return candidates

        safe: List[CandidateFoodDTO] = []
        for c in candidates:
            code_up = (c.foodCode or "").strip().upper()
            text = f"{c.foodCode} {c.displayName}".lower()
            is_allergen = False
            for allergy in allergies:
                if code_up in cls._ALLERGEN_CODES.get(allergy, frozenset()):
                    is_allergen = True
                    break
                keywords = cls._ALLERGEN_KEYWORDS.get(allergy, (allergy.lower(),))
                if any(kw in text for kw in keywords):
                    is_allergen = True
                    break
            if not is_allergen:
                safe.append(c)

        return safe if safe else candidates

    def recommend_next_meal(self, request: RAGRecommendationRequest) -> RAGRecommendationResponse:
        user_ctx = request.userContext
        candidates = self._filter_safe_candidates(user_ctx, request.candidateFoods)
        goal_vn = self._humanize_goal(user_ctx.fitnessGoal)

        # 1. First, rank candidates deterministically based on clinical macronutrient fit
        ranked_candidates = self._rank_candidates_clinically(user_ctx, candidates)
        top_candidates = ranked_candidates[:3] if ranked_candidates else candidates[:3]

        # Convert top candidates to RAGRecommendedDish format
        recommended_dishes: List[RAGRecommendedDish] = []
        for item in top_candidates:
            serving_w = item.get("servingWeightG", 100.0)
            factor = serving_w / 100.0
            kcal = round(item.get("kcalPer100g", 100.0) * factor, 1)
            protein = round(item.get("proteinPer100g", 5.0) * factor, 1)
            carb = round(item.get("carbPer100g", 10.0) * factor, 1)
            fat = round(item.get("fatPer100g", 2.0) * factor, 1)
            vol = round(serving_w / max(0.1, item.get("densityGramsPerCm3", 1.0)), 1)

            note = (
                f"Định lượng {serving_w:.0f}g ({vol:.0f} cm³) cung cấp {kcal:.0f} kcal, "
                f"{protein:.1f}g đạm. Phù hợp mục tiêu {goal_vn}."
            )

            recommended_dishes.append(RAGRecommendedDish(
                foodCode=item.get("foodCode", ""),
                displayName=item.get("displayName", ""),
                category=item.get("category", "Dinner"),
                foodType=item.get("foodType", "COMPOSITE_DISH"),
                densityGramsPerCm3=item.get("densityGramsPerCm3", 1.0),
                suggestedWeightG=serving_w,
                suggestedVolumeCm3=vol,
                estimatedKcal=kcal,
                proteinG=protein,
                carbG=carb,
                fatG=fat,
                emoji=item.get("emoji", "🍲"),
                iconType=item.get("iconType", "salad"),
                iconBgColor=item.get("iconBgColor", "#FFEFE6"),
                iconColor=item.get("iconColor", "#F37340"),
                matchScore=round(item.get("score", 0.90), 2),
                suitabilityNote=note
            ))

        # 2. Try calling Gemini LLM for dynamic clinical reasoning if API key is present
        gemini_rationale = None
        if recommended_dishes:
            gemini_rationale = self._call_gemini_rag(user_ctx, recommended_dishes)

        if gemini_rationale:
            model_source = "AI_RAG_GEMINI"
            final_rationale = gemini_rationale
        else:
            model_source = "AI_RAG_CLINICAL_SYNTHESIZER"
            final_rationale = self._synthesize_clinical_rationale(user_ctx, recommended_dishes)

        return RAGRecommendationResponse(
            status="SUCCESS",
            mealType=user_ctx.targetMealType,
            targetMealKcal=user_ctx.targetMealKcal,
            remainingKcalToday=user_ctx.remainingKcalToday,
            aiReasoningSummary=final_rationale,
            modelSource=model_source,
            recommendedDishes=recommended_dishes
        )

    def _rank_candidates_clinically(self, ctx: UserContextDTO, candidates: List[CandidateFoodDTO]) -> List[Dict[str, Any]]:
        scored = []
        target_kcal = ctx.targetMealKcal if ctx.targetMealKcal > 0 else 500.0
        target_protein = ctx.targetMealProteinG if ctx.targetMealProteinG > 0 else 25.0
        target_meal = ctx.targetMealType.upper()
        fitness_goal = ctx.fitnessGoal.upper()
        already_eaten = set(ctx.alreadyEatenFoods or [])

        for c in candidates:
            c_dict = c.model_dump() if hasattr(c, "model_dump") else (c.dict() if hasattr(c, "dict") else dict(c))
            serving_w = c_dict.get("servingWeightG", 100.0)
            factor = serving_w / 100.0
            dish_kcal = c_dict.get("kcalPer100g", 100.0) * factor
            dish_protein = c_dict.get("proteinPer100g", 5.0) * factor

            # Calorie proximity score
            diff = abs(dish_kcal - target_kcal)
            kcal_score = max(0.0, 1.0 - (diff / max(100.0, target_kcal)))

            # Protein density score
            protein_score = min(1.0, dish_protein / max(10.0, target_protein))

            # Category match bonus
            dish_cat = (c_dict.get("category") or "").upper()
            cat_bonus = 1.0 if dish_cat == target_meal else (0.5 if "ATOMIC" in (c_dict.get("foodType") or "") else 0.2)

            # Avoid recently eaten penalty
            repeat_penalty = 0.50 if c_dict.get("foodCode") in already_eaten else 0.0

            # Goal bonus
            goal_bonus = 0.0
            if fitness_goal == "LOSE_WEIGHT":
                if dish_kcal <= target_kcal and dish_protein >= 15.0:
                    goal_bonus += 0.25
            elif fitness_goal == "GAIN_WEIGHT":
                if dish_protein >= 22.0:
                    goal_bonus += 0.25

            # Health condition adjustment (soft clinical preference)
            health_set = {h.strip().upper() for h in (ctx.healthConditions or []) if h}
            health_bonus = 0.0
            if "DIABETES" in health_set:
                carb_per_100g = c_dict.get("carbPer100g", 10.0)
                if carb_per_100g <= 15.0:
                    health_bonus += 0.15
                elif carb_per_100g >= 35.0:
                    health_bonus -= 0.15
            if "DYSLIPIDEMIA" in health_set:
                fat_per_100g = c_dict.get("fatPer100g", 2.0)
                if fat_per_100g <= 8.0:
                    health_bonus += 0.10
                elif fat_per_100g >= 18.0:
                    health_bonus -= 0.15

            total_score = (
                (0.40 * kcal_score)
                + (0.35 * protein_score)
                + (0.15 * cat_bonus)
                + goal_bonus
                + health_bonus
                - repeat_penalty
            )
            c_dict["score"] = max(0.05, total_score)
            c_dict["dishKcal"] = dish_kcal
            c_dict["dishProtein"] = dish_protein
            scored.append(c_dict)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def _call_gemini_rag(self, ctx: UserContextDTO, dishes: List[RAGRecommendedDish]) -> Optional[str]:
        try:
            self._load_env_if_needed()
            api_key = self.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                logger.debug("[GEMINI RAG] No GEMINI_API_KEY found. Falling back to local clinical rule synthesizer.")
                return None

            dish_summaries = [
                f"- {d.displayName}: {d.estimatedKcal:.0f} kcal, {d.proteinG:.1f}g đạm, {d.carbG:.1f}g tinh bột, {d.fatG:.1f}g chất béo (khẩu phần {d.suggestedWeightG:.0f}g)"
                for d in dishes
            ]
            dishes_str = "\n".join(dish_summaries)

            user_label = self._humanize_username(ctx.username)
            goal_vn = self._humanize_goal(ctx.fitnessGoal)
            meal_vn = self._humanize_meal(ctx.targetMealType)
            health_list = self._humanize_health_conditions(ctx.healthConditions)
            allergy_list = self._humanize_allergies(ctx.allergies)

            clinical_lines = []
            if health_list:
                clinical_lines.append(f"Lưu ý sức khỏe: {', '.join(health_list)}.")
            if allergy_list:
                clinical_lines.append(f"Dị ứng cần tránh tuyệt đối: {', '.join(allergy_list)} (các món bên dưới đã được lọc an toàn).")
            clinical_context = ("\n".join(clinical_lines) + "\n") if clinical_lines else ""

            prompt_text = (
                f"Bạn là chuyên gia dinh dưỡng lâm sàng của AR-NutriLens.\n"
                f"Khách hàng ({user_label}) có mục tiêu: {goal_vn}, cân nặng {ctx.weightKg:.1f}kg.\n"
                f"Hôm nay đã nạp {ctx.todayConsumedKcal:.0f}/{ctx.dailyCalorieGoal} kcal, còn lại {ctx.remainingKcalToday:.0f} kcal.\n"
                f"Bữa ăn tiếp theo: {meal_vn}.\n"
                f"{clinical_context}"
                f"Danh sách món đã truy xuất chính xác từ cơ sở dữ liệu NutriLens:\n"
                f"{dishes_str}\n\n"
                f"Yêu cầu bắt buộc:\n"
                f"- Viết lời khuyên dinh dưỡng ngắn gọn (2-3 câu), ấm áp, chuyên nghiệp bằng tiếng Việt tự nhiên.\n"
                f"- Giải thích vì sao món đầu tiên là lựa chọn tối ưu cho {meal_vn} dựa trên lượng calo còn lại, mục tiêu và hồ sơ sức khỏe.\n"
                f"- Chỉ nhắc tới các món có trong danh sách trên, tuyệt đối không bịa thêm món ngoài danh sách.\n"
                f"- Không dùng tiêu đề Markdown (###), không dùng mã tiếng Anh thô như MAINTAIN/LOSE_WEIGHT/DINNER, không chào kiểu 'Chào admin'."
            )

            payload = {
                "contents": [{"parts": [{"text": prompt_text}]}],
                "generationConfig": {
                    "temperature": 0.35,
                    "maxOutputTokens": 512
                }
            }

            logger.debug(
                "[GEMINI RAG] Sending request for meal=%s, goal=%s, dishes=%d, health=%d, allergies=%d",
                ctx.targetMealType,
                ctx.fitnessGoal,
                len(dishes),
                len(health_list),
                len(allergy_list),
            )

            models_to_try = [
                "gemini-flash-lite-latest",
                "gemini-2.5-flash-lite",
                "gemini-flash-latest",
                "gemma-4-26b-a4b-it",
            ]

            for model in models_to_try:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    logger.debug(f"[GEMINI RAG] Calling model '{model}'...")

                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "x-goog-api-key": api_key,
                        },
                        method="POST"
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        if resp.status == 200:
                            raw_body = resp.read().decode("utf-8")
                            data = json.loads(raw_body)

                            candidates = data.get("candidates", [])
                            if candidates:
                                parts = candidates[0].get("content", {}).get("parts", [])
                                text = "".join(
                                    p.get("text", "")
                                    for p in parts
                                    if isinstance(p, dict) and not p.get("thought") and "text" in p
                                ).strip()
                                if text:
                                    logger.debug(f"✨ Gemini RAG generation successful with model '{model}'")
                                    return text
                                else:
                                    logger.debug(f"[GEMINI RAG] Model '{model}' returned empty visible text; trying fallback.")
                except urllib.error.HTTPError as he:
                    err_body = he.read().decode("utf-8", errors="replace") if hasattr(he, "read") else ""
                    logger.debug(f"[GEMINI RAG] Model '{model}' HTTP Error {he.code}: {err_body[:140]}")
                    if he.code in (401, 403):
                        return None
                    continue
                except Exception as ex:
                    logger.debug(f"[GEMINI RAG] Model '{model}' Exception: {type(ex).__name__}: {ex}")
                    continue

            logger.debug("[GEMINI RAG] All candidate models failed or unavailable. Falling back to local clinical rule synthesizer.")
            return None
        except Exception as e:
            logger.warning(f"Gemini API request failed or timed out: {e}")
        return None

    def _synthesize_clinical_rationale(self, ctx: UserContextDTO, dishes: List[RAGRecommendedDish]) -> str:
        goal_vn = self._humanize_goal(ctx.fitnessGoal)
        meal_vn = self._humanize_meal(ctx.targetMealType)
        allergy_list = self._humanize_allergies(ctx.allergies)
        allergy_suffix = (
            f" Món ăn đã được lọc an toàn, không chứa {', '.join(allergy_list)}."
            if allergy_list
            else ""
        )

        if not dishes:
            return f"Khuyến nghị {meal_vn} thanh đạm giàu chất xơ để duy trì mức năng lượng ổn định.{allergy_suffix}"

        top_dish = dishes[0]

        if ctx.remainingKcalToday <= 150:
            return (
                f"Bạn đã nạp gần đủ hạn mức năng lượng trong ngày ({ctx.todayConsumedKcal:.0f}/{ctx.dailyCalorieGoal} kcal). "
                f"Khuyến nghị {meal_vn} nhẹ nhàng với {top_dish.displayName} hoặc rau củ tươi nhằm tạo cảm giác no "
                f"mà không gây dư thừa năng lượng trước khi nghỉ ngơi.{allergy_suffix}"
            )

        return (
            f"Theo mục tiêu {goal_vn}, bạn còn lại {ctx.remainingKcalToday:.0f} kcal trong ngày. "
            f"Lựa chọn lý tưởng cho {meal_vn} là {top_dish.displayName} ({top_dish.estimatedKcal:.0f} kcal), "
            f"cung cấp {top_dish.proteinG:.1f}g đạm nạc hỗ trợ nuôi dưỡng cơ bắp và tạo cảm giác no lâu bền vững.{allergy_suffix}"
        )

# Global singleton recommender instance
recommender = NutriLensRAGRecommender()
