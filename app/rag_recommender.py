# ai-service/app/rag_recommender.py
import os
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
import httpx
from app.schemas import (
    UserContextDTO,
    CandidateFoodDTO,
    RAGRecommendationRequest,
    RAGRecommendedDish,
    RAGRecommendationResponse,
)

logger = logging.getLogger("nutrilens-ai")


class NutriLensRAGRecommender:
    """
    RAG-driven Nutrition Recommendation Engine (v2).
    - Strict DB-driven allergy hard-block (NEVER falls back to allergenic dishes).
    - Clinical 5-condition scoring (DIABETES, GOUT, HYPERTENSION, DYSLIPIDEMIA, GASTRITIS) + Macro-Gap awareness.
    - Eat Clean Combo Composer (Protein + Clean Carb + Veg/Healthy Fat) activated specifically for LOSE_WEIGHT / GAIN_WEIGHT goals.
    - Non-blocking httpx client with per-model circuit-breaker cooldown and bounded wall-clock budget (<= 8s).
    """

    DEFAULT_RECOMMENDER_MODELS = [
        "gemini-flash-lite-latest",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
        "gemma-4-26b-a4b-it",
    ]
    MODEL_COOLDOWN_SECONDS = 90.0
    PER_MODEL_TIMEOUT_SECONDS = 3.5
    TOTAL_LLM_BUDGET_SECONDS = 8.0

    @staticmethod
    def _load_env_if_needed():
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
            r"c:\Users\baoph\OneDrive\Desktop\AR-nutrilens\ai-service\.env",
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

        try:
            import winreg
            for root, subkey in [
                (winreg.HKEY_CURRENT_USER, r"Environment"),
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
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

        if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            logger.info("ℹ️ No GEMINI_API_KEY detected in .env or environment")

    def __init__(self):
        self._load_env_if_needed()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self._model_cooldowns: Dict[str, float] = {}
        if self.gemini_api_key:
            masked = self.gemini_api_key[:6] + "..." + self.gemini_api_key[-4:] if len(self.gemini_api_key) > 10 else "***"
            logger.info(f"✨ Gemini API Key active ({masked}) for RAG Meal Recommender v2")
        else:
            logger.info("ℹ️ No GEMINI_API_KEY set; using high-precision Clinical Knowledge Synthesizer v2")

    _GOAL_LABELS = {
        "LOSE_WEIGHT": "giảm mỡ & kiểm soát calo",
        "GAIN_WEIGHT": "tăng cơ & phục hồi thể lực",
        "GAIN_MUSCLE": "tăng cơ & phục hồi thể lực",
        "MAINTAIN": "duy trì vóc dáng cân đối",
    }

    _COMBO_ELIGIBLE_GOALS = frozenset({"LOSE_WEIGHT", "GAIN_WEIGHT", "GAIN_MUSCLE"})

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
        "CRUSTACEAN": "giáp xác (tôm, cua, mắm ruốc)",
        "FISH": "cá và nước mắm",
        "MOLLUSK": "nhuyễn thể (mực, nghêu, ốc)",
        "PEANUT": "đậu phộng",
        "EGG": "trứng",
        "DAIRY": "sữa và chế phẩm từ sữa",
        "SOY": "đậu nành",
        "GLUTEN": "gluten / lúa mì",
        "SESAME": "mè / vừng",
        "TREE_NUT": "hạt cây",
    }

    _ALLERGEN_KEYWORDS = {
        "SEAFOOD": ("shrimp", "tôm", "cua", "crab", "fish", "cá", "salmon", "squid", "mực", "seafood", "hải sản", "mắm tôm", "mắm cá", "mắm ruốc"),
        "CRUSTACEAN": ("shrimp", "tôm", "cua", "crab", "ghẹ", "mắm tôm", "mắm ruốc", "tép"),
        "FISH": ("fish", "cá", "salmon", "chả cá", "mắm cá", "cá hồi"),
        "MOLLUSK": ("squid", "mực", "nghêu", "ốc", "sò", "hàu"),
        "PEANUT": ("peanut", "đậu phộng", "lạc"),
        "EGG": ("egg", "trứng"),
        "DAIRY": ("milk", "sữa", "cheese", "phô mai", "yogurt", "butter", "bơ sữa"),
        "SOY": ("soy", "đậu nành", "tofu", "đậu phụ", "đậu hũ", "xì dầu"),
        "GLUTEN": ("bánh mì", "mì", "pasta", "wheat", "gluten"),
        "SESAME": ("mè", "vừng", "sesame"),
        "TREE_NUT": ("hạt điều", "hạnh nhân", "óc chó", "almond", "cashew", "walnut"),
    }

    _ALLERGEN_CODES = {
        "SEAFOOD": frozenset({
            "SHRIMP_BOILED", "GOI_CUON", "BUN_BO_HUE", "BUN_DAU_MAM_TOM",
            "SALMON_FILLET", "SALMON_STEAK", "CANH_CHUA", "CANH_CHUA_CA_HOI",
            "BANH_CANH", "BANH_KHOT", "BANH_TRANG_TRON", "BANH_XEO",
            "BUN_MAM", "BUN_RIEU", "CHA_GIO", "HU_TIEU", "LAU",
            "BANH_BEO", "BUN_CHA_CA", "MI_QUANG",
        }),
        "CRUSTACEAN": frozenset({
            "SHRIMP_BOILED", "GOI_CUON", "BUN_BO_HUE", "BUN_DAU_MAM_TOM",
            "BANH_CANH", "BANH_KHOT", "BANH_TRANG_TRON", "BANH_XEO",
            "BUN_MAM", "BUN_RIEU", "CHA_GIO", "HU_TIEU", "LAU", "BANH_BEO", "MI_QUANG",
        }),
        "FISH": frozenset({
            "SALMON_FILLET", "SALMON_STEAK", "CANH_CHUA", "CANH_CHUA_CA_HOI",
            "BUN_MAM", "BUN_CHA_CA",
        }),
        "MOLLUSK": frozenset({"BUN_MAM", "LAU", "HU_TIEU"}),
        "PEANUT": frozenset({"BUN_THIT_NUONG", "GOI_CUON", "BANH_TRANG_TRON", "BO_LA_LOT", "MI_QUANG"}),
        "EGG": frozenset({
            "BOILED_EGG", "SALAD_EGG", "COM_TAM", "COM_RANG", "BANH_MI",
            "BANH_TRANG_TRON", "CHA_GIO", "HU_TIEU", "MI_XAO", "THIT_KHO", "MI_QUANG",
        }),
        "DAIRY": frozenset({"SUA_CHUA", "BANH_MI"}),
        "SOY": frozenset({"TOFU_STEAMED", "BUN_DAU_MAM_TOM", "BUN_RIEU", "MI_XAO"}),
        "GLUTEN": frozenset({"BANH_MI", "MI_XAO", "MI_QUANG"}),
        "SESAME": frozenset({"MI_QUANG"}),
        "TREE_NUT": frozenset(),
    }

    # Defense-in-depth condition risk fallback map (supplementing DB `conditionRisks`)
    _CONDITION_RISK_CODES = {
        "GOUT": frozenset({
            "CHAO_LONG", "SHRIMP_BOILED", "BUN_RIEU", "BUN_MAM", "BUN_BO_HUE",
            "BO_KHO", "BO_LA_LOT", "LAU", "PHO_BO", "BEEF_LEAN",
        }),
        "HYPERTENSION": frozenset({
            "BUN_BO_HUE", "BUN_DAU_MAM_TOM", "BUN_MAM", "BUN_RIEU", "PHO_BO",
            "HU_TIEU", "MI_QUANG", "THIT_KHO", "HEO_QUAY", "LAU", "BANH_TRANG_TRON",
        }),
        "DIABETES": frozenset({
            "XOI_XEO", "BANH_CHUNG", "COM_RANG", "COM_TAM", "BANH_MI", "RICE_WHITE",
            "BANH_CUON", "BANH_GIO", "DUA_HAU",
        }),
        "DYSLIPIDEMIA": frozenset({
            "CHAO_LONG", "HEO_QUAY", "THIT_KHO", "CHA_GIO", "BANH_XEO", "BANH_KHOT",
            "COM_RANG", "COM_TAM", "BO_KHO", "MI_XAO", "BUN_CHA_HA_NOI",
        }),
        "GASTRITIS": frozenset({
            "BUN_BO_HUE", "BUN_MAM", "BANH_TRANG_TRON", "CANH_CHUA", "CANH_CHUA_CA_HOI",
            "CAM_SANH", "CHA_GIO", "BANH_XEO", "HEO_QUAY", "BO_KHO",
        }),
    }

    _PROTEIN_ATOMIC_CODES = frozenset({
        "CHICKEN_BREAST", "SALMON_FILLET", "BEEF_LEAN", "SHRIMP_BOILED",
        "BOILED_EGG", "TOFU_STEAMED",
    })
    _CARB_ATOMIC_CODES = frozenset({
        "SWEET_POTATO", "CORN_BOILED", "OATMEAL_BOWL", "RICE_WHITE", "BANANA",
    })
    _VEG_FAT_ATOMIC_CODES = frozenset({
        "BROCCOLI", "SALAD_GREENS", "CUCUMBER", "CARROT_BOILED",
        "TOMATO_CHERRY", "MUSHROOM", "AVOCADO",
    })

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
        seen = set()
        for item in allergies or []:
            key = (item or "").split(":", 1)[0].strip().upper()
            if not key or key == "NONE" or key in seen:
                continue
            seen.add(key)
            result.append(cls._ALLERGY_LABELS.get(key, item.strip()))
        return result

    @classmethod
    def _expand_allergy_codes(cls, raw_allergies: Optional[List[str]]) -> List[str]:
        expanded: List[str] = []
        seen = set()
        for item in raw_allergies or []:
            base = (item or "").split(":", 1)[0].strip().upper()
            if not base or base == "NONE":
                continue
            if base not in seen:
                seen.add(base)
                expanded.append(base)
            if base == "SEAFOOD":
                for sub in ("CRUSTACEAN", "FISH", "MOLLUSK"):
                    if sub not in seen:
                        seen.add(sub)
                        expanded.append(sub)
            elif base in ("CRUSTACEAN", "FISH", "MOLLUSK") and "SEAFOOD" not in seen:
                seen.add("SEAFOOD")
                expanded.append("SEAFOOD")
        return expanded

    @classmethod
    def _filter_safe_candidates(cls, ctx: UserContextDTO, candidates: List[CandidateFoodDTO]) -> List[CandidateFoodDTO]:
        """
        Strict clinical allergy hard-block.
        Checks DB-provided `allergenTags` first, then canonical code & keyword defense-in-depth.
        Supports optional ':SEVERE'/':MILD' suffix and SEAFOOD <-> CRUSTACEAN/FISH/MOLLUSK taxonomy.
        CRITICAL: NEVER falls back to returning allergenic candidates when `safe` is empty.
        """
        allergies = cls._expand_allergy_codes(ctx.allergies)
        if not allergies or not candidates:
            return candidates

        safe: List[CandidateFoodDTO] = []
        for c in candidates:
            code_up = (c.foodCode or "").strip().upper()
            text = f"{c.foodCode} {c.displayName}".lower()
            db_tags = {t.strip().upper() for t in (getattr(c, "allergenTags", None) or []) if t and t.strip()}
            is_allergen = False
            for allergy in allergies:
                if allergy in db_tags:
                    is_allergen = True
                    break
                if code_up in cls._ALLERGEN_CODES.get(allergy, frozenset()):
                    is_allergen = True
                    break
                keywords = cls._ALLERGEN_KEYWORDS.get(allergy, (allergy.lower(),))
                if any(kw in text for kw in keywords):
                    is_allergen = True
                    break
            if not is_allergen:
                safe.append(c)

        return safe

    @classmethod
    def _get_condition_risks_for_item(cls, item_dict: Dict[str, Any]) -> set:
        risks = {r.strip().upper() for r in (item_dict.get("conditionRisks") or []) if r and r.strip()}
        code_up = (item_dict.get("foodCode") or "").strip().upper()
        for cond, code_set in cls._CONDITION_RISK_CODES.items():
            if code_up in code_set:
                risks.add(cond)
        return risks

    def recommend_next_meal(self, request: RAGRecommendationRequest) -> RAGRecommendationResponse:
        user_ctx = request.userContext
        allergies_clean = [a.strip().upper() for a in (user_ctx.allergies or []) if a and a.strip().upper() != "NONE"]
        candidates = self._filter_safe_candidates(user_ctx, request.candidateFoods)

        # Strict clinical safety guard: never suggest unsafe food when allergies eliminate all candidates
        if request.candidateFoods and not candidates and allergies_clean:
            allergy_vn = ", ".join(self._humanize_allergies(allergies_clean))
            warning_msg = f"Không có món ăn an toàn tuyệt đối tránh được toàn bộ nhóm dị ứng: {allergy_vn}."
            return RAGRecommendationResponse(
                status="SUCCESS",
                mealType=user_ctx.targetMealType,
                targetMealKcal=user_ctx.targetMealKcal,
                remainingKcalToday=user_ctx.remainingKcalToday,
                aiReasoningSummary=(
                    f"Hiện chưa có món ăn nào trong danh mục hoàn toàn tránh được tất cả nhóm dị ứng bạn đã khai báo ({allergy_vn}). "
                    "Để bảo đảm an toàn lâm sàng tuyệt đối, hệ thống không gợi ý món có nguy cơ dị ứng. "
                    "Bạn hãy kiểm tra lại hồ sơ dị ứng hoặc dùng tính năng Quét AI (Gemini Vision) để kiểm tra món ăn an toàn bên ngoài."
                ),
                modelSource="CLINICAL_ALLERGY_GUARD",
                recommendationType="NO_SAFE_MATCH",
                recommendedDishes=[],
                comboItems=[],
                clinicalWarnings=[warning_msg],
            )

        goal_upper = (user_ctx.fitnessGoal or "MAINTAIN").strip().upper()
        goal_vn = self._humanize_goal(goal_upper)

        # 1. Rank single candidates deterministically using 5-condition clinical scoring + macro-gap
        ranked_single = self._rank_candidates_clinically(user_ctx, candidates)

        # 2. Eat Clean Meal Combo Composer: ONLY active for LOSE_WEIGHT / GAIN_WEIGHT (per user requirement)
        combo_entry: Optional[Tuple[RAGRecommendedDish, List[RAGRecommendedDish], float]] = None
        if goal_upper in self._COMBO_ELIGIBLE_GOALS:
            combo_entry = self._compose_eat_clean_combo(user_ctx, ranked_single)

        top_single_dishes: List[RAGRecommendedDish] = [
            self._dict_to_recommended_dish(item, goal_vn) for item in ranked_single[:3]
        ]

        # Decide whether Eat Clean Combo wins #1 vs single composite dish
        recommendation_type = "SINGLE_DISH"
        combo_items: List[RAGRecommendedDish] = []
        recommended_dishes: List[RAGRecommendedDish] = list(top_single_dishes)

        if combo_entry is not None:
            combo_summary_dish, components, combo_score = combo_entry
            top_single_score = ranked_single[0]["score"] if ranked_single else 0.0
            # Combo wins when its clinical/macro score beats or closely rivals single dishes
            if combo_score >= top_single_score - 0.03:
                recommendation_type = "EAT_CLEAN_COMBO"
                combo_items = components
                recommended_dishes = [combo_summary_dish] + top_single_dishes[:2]

        # 3. Call Gemini LLM (httpx + circuit breaker + <= 8s wall-clock budget)
        gemini_rationale = None
        used_model = None
        if recommended_dishes:
            if recommendation_type == "EAT_CLEAN_COMBO" and combo_items:
                raw_llm = self._call_gemini_rag(
                    user_ctx,
                    recommended_dishes,
                    recommendation_type=recommendation_type,
                    combo_items=combo_items,
                )
            else:
                raw_llm = self._call_gemini_rag(user_ctx, recommended_dishes)
            if isinstance(raw_llm, tuple):
                gemini_rationale, used_model = raw_llm
            else:
                gemini_rationale = raw_llm

        if gemini_rationale:
            model_source = f"AI_RAG_GEMINI ({used_model})" if used_model else "AI_RAG_GEMINI"
            final_rationale = gemini_rationale
        else:
            model_source = "AI_RAG_CLINICAL_SYNTHESIZER"
            final_rationale = self._synthesize_clinical_rationale(
                user_ctx,
                recommended_dishes,
                recommendation_type=recommendation_type,
                combo_items=combo_items,
            )

        return RAGRecommendationResponse(
            status="SUCCESS",
            mealType=user_ctx.targetMealType,
            targetMealKcal=user_ctx.targetMealKcal,
            remainingKcalToday=user_ctx.remainingKcalToday,
            aiReasoningSummary=final_rationale,
            modelSource=model_source,
            recommendationType=recommendation_type,
            recommendedDishes=recommended_dishes,
            comboItems=combo_items,
            clinicalWarnings=[],
        )

    @staticmethod
    def _dict_to_recommended_dish(item: Dict[str, Any], goal_vn: str) -> RAGRecommendedDish:
        serving_w = float(item.get("servingWeightG", 100.0) or 100.0)
        factor = serving_w / 100.0
        kcal = round(float(item.get("kcalPer100g", 100.0) or 0.0) * factor, 1)
        protein = round(float(item.get("proteinPer100g", 5.0) or 0.0) * factor, 1)
        carb = round(float(item.get("carbPer100g", 10.0) or 0.0) * factor, 1)
        fat = round(float(item.get("fatPer100g", 2.0) or 0.0) * factor, 1)
        density = max(0.1, float(item.get("densityGramsPerCm3", 1.0) or 1.0))
        vol = round(serving_w / density, 1)

        note = (
            f"Định lượng {serving_w:.0f}g ({vol:.0f} cm³) cung cấp {kcal:.0f} kcal, "
            f"{protein:.1f}g đạm. Phù hợp mục tiêu {goal_vn}."
        )

        return RAGRecommendedDish(
            foodCode=item.get("foodCode", ""),
            displayName=item.get("displayName", ""),
            category=item.get("category", "Dinner"),
            foodType=item.get("foodType", "COMPOSITE_DISH"),
            densityGramsPerCm3=density,
            suggestedWeightG=round(serving_w, 1),
            suggestedVolumeCm3=vol,
            estimatedKcal=kcal,
            proteinG=protein,
            carbG=carb,
            fatG=fat,
            emoji=item.get("emoji", "🍲"),
            iconType=item.get("iconType", "salad"),
            iconBgColor=item.get("iconBgColor", "#FFEFE6"),
            iconColor=item.get("iconColor", "#F37340"),
            matchScore=round(float(item.get("score", 0.90)), 2),
            suitabilityNote=note,
        )

    def _rank_candidates_clinically(self, ctx: UserContextDTO, candidates: List[CandidateFoodDTO]) -> List[Dict[str, Any]]:
        scored = []
        target_kcal = ctx.targetMealKcal if ctx.targetMealKcal > 0 else 500.0
        target_protein = ctx.targetMealProteinG if ctx.targetMealProteinG > 0 else 25.0
        target_meal = (ctx.targetMealType or "DINNER").upper()
        fitness_goal = (ctx.fitnessGoal or "MAINTAIN").upper()
        already_eaten = {c.strip().upper() for c in (ctx.alreadyEatenFoods or []) if c}
        health_set = {h.strip().upper() for h in (ctx.healthConditions or []) if h and h.strip().upper() != "NONE"}

        # Daily protein gap awareness
        daily_protein_target = ctx.dailyProteinTargetG or (
            max(60.0, ctx.weightKg * (2.0 if fitness_goal in ("GAIN_WEIGHT", "GAIN_MUSCLE") else 1.6))
        )
        remaining_protein_today = max(0.0, daily_protein_target - float(ctx.todayConsumedProteinG or 0.0))
        high_protein_deficit = remaining_protein_today >= 45.0

        for c in candidates:
            c_dict = c.model_dump() if hasattr(c, "model_dump") else (c.dict() if hasattr(c, "dict") else dict(c))
            serving_w = float(c_dict.get("servingWeightG", 100.0) or 100.0)
            factor = serving_w / 100.0
            kcal_100 = float(c_dict.get("kcalPer100g", 100.0) or 0.0)
            protein_100 = float(c_dict.get("proteinPer100g", 5.0) or 0.0)
            carb_100 = float(c_dict.get("carbPer100g", 10.0) or 0.0)
            fat_100 = float(c_dict.get("fatPer100g", 2.0) or 0.0)

            dish_kcal = kcal_100 * factor
            dish_protein = protein_100 * factor
            code_up = (c_dict.get("foodCode") or "").strip().upper()
            food_type = (c_dict.get("foodType") or "COMPOSITE_DISH").upper()

            # 1. Calorie proximity score
            diff = abs(dish_kcal - target_kcal)
            kcal_score = max(0.0, 1.0 - (diff / max(120.0, target_kcal)))

            # 2. Protein fit + macro-gap bonus
            protein_score = min(1.0, dish_protein / max(10.0, target_protein))
            macro_gap_bonus = 0.0
            if high_protein_deficit and (dish_protein >= target_protein * 0.85 or protein_100 >= 15.0):
                macro_gap_bonus = 0.14

            # 3. Category & meal-completeness fit
            dish_cat = (c_dict.get("category") or "").upper()
            cat_bonus = 1.0 if dish_cat == target_meal else (0.45 if "ATOMIC" in food_type else 0.25)
            # Standalone single atomic ingredient is less complete for main meals (Lunch/Dinner)
            standalone_atomic_penalty = 0.0
            if "ATOMIC" in food_type and target_meal in ("LUNCH", "DINNER") and dish_kcal < 260.0:
                standalone_atomic_penalty = 0.18

            # 4. Anti-repeat penalty
            repeat_penalty = 0.50 if code_up in already_eaten else 0.0

            # 5. Goal bonus
            goal_bonus = 0.0
            if fitness_goal == "LOSE_WEIGHT":
                if dish_kcal <= target_kcal * 1.05 and dish_protein >= 15.0:
                    goal_bonus += 0.22
                elif dish_kcal > target_kcal * 1.35:
                    goal_bonus -= 0.15
            elif fitness_goal in ("GAIN_WEIGHT", "GAIN_MUSCLE"):
                if dish_protein >= 22.0:
                    goal_bonus += 0.24
                if dish_kcal >= target_kcal * 0.85:
                    goal_bonus += 0.08

            # 6. Clinical 5-Condition Scoring (DB `conditionRisks` + macro heuristics)
            item_risks = self._get_condition_risks_for_item(c_dict)
            health_adjustment = 0.0
            matched_risks = health_set.intersection(item_risks)
            if matched_risks:
                health_adjustment -= 0.34 * len(matched_risks)

            if "DIABETES" in health_set:
                if carb_100 <= 14.0:
                    health_adjustment += 0.14
                elif carb_100 >= 32.0:
                    health_adjustment -= 0.18
            if "DYSLIPIDEMIA" in health_set:
                if fat_100 <= 6.0:
                    health_adjustment += 0.12
                elif fat_100 >= 15.0:
                    health_adjustment -= 0.18
            if "GOUT" in health_set and "GOUT" not in matched_risks:
                if protein_100 <= 12.0 or code_up in ("TOFU_STEAMED", "BOILED_EGG", "SUA_CHUA", "BROCCOLI", "SWEET_POTATO"):
                    health_adjustment += 0.10
            if "HYPERTENSION" in health_set and "HYPERTENSION" not in matched_risks:
                if "ATOMIC" in food_type:
                    health_adjustment += 0.10
            if "GASTRITIS" in health_set and "GASTRITIS" not in matched_risks:
                if fat_100 <= 8.0:
                    health_adjustment += 0.08

            total_score = (
                (0.38 * kcal_score)
                + (0.30 * protein_score)
                + (0.14 * cat_bonus)
                + goal_bonus
                + macro_gap_bonus
                + health_adjustment
                - repeat_penalty
                - standalone_atomic_penalty
            )
            c_dict["score"] = max(0.05, round(total_score, 4))
            c_dict["dishKcal"] = dish_kcal
            c_dict["dishProtein"] = dish_protein
            c_dict["matchedRisks"] = sorted(matched_risks)
            scored.append(c_dict)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def _compose_eat_clean_combo(
        self,
        ctx: UserContextDTO,
        ranked_items: List[Dict[str, Any]],
    ) -> Optional[Tuple[RAGRecommendedDish, List[RAGRecommendedDish], float]]:
        """
        Builds a balanced 3-component Eat Clean plate (Lean Protein + Clean Carb + Veg/Healthy Fat)
        exclusively from safe ATOMIC_INGREDIENT DB candidates.
        Called ONLY when user goal is LOSE_WEIGHT or GAIN_WEIGHT / GAIN_MUSCLE.
        """
        target_meal = (ctx.targetMealType or "DINNER").upper()
        if target_meal == "SNACK":
            return None

        atomic_items = [
            it for it in ranked_items
            if "ATOMIC" in (it.get("foodType") or "").upper()
        ]
        if len(atomic_items) < 2:
            return None

        already_eaten = {c.strip().upper() for c in (ctx.alreadyEatenFoods or []) if c}
        health_set = {h.strip().upper() for h in (ctx.healthConditions or []) if h and h.strip().upper() != "NONE"}

        def _pool_sort_key(it: Dict[str, Any], prefer_protein: bool = False):
            code = (it.get("foodCode") or "").upper()
            risks = len(health_set.intersection(self._get_condition_risks_for_item(it)))
            repeated = 1 if code in already_eaten else 0
            primary = -float(it.get("proteinPer100g", 0.0)) if prefer_protein else -float(it.get("score", 0.0))
            return (risks, repeated, primary)

        protein_pool = [
            it for it in atomic_items
            if (it.get("foodCode") or "").upper() in self._PROTEIN_ATOMIC_CODES
            or float(it.get("proteinPer100g", 0.0)) >= 11.0
        ]
        carb_pool = [
            it for it in atomic_items
            if (it.get("foodCode") or "").upper() in self._CARB_ATOMIC_CODES
            or (
                float(it.get("carbPer100g", 0.0)) >= 15.0
                and float(it.get("proteinPer100g", 0.0)) < 11.0
                and float(it.get("kcalPer100g", 0.0)) <= 260.0
            )
        ]
        veg_pool = [
            it for it in atomic_items
            if (it.get("foodCode") or "").upper() in self._VEG_FAT_ATOMIC_CODES
            or (
                float(it.get("kcalPer100g", 0.0)) <= 65.0
                and float(it.get("carbPer100g", 0.0)) <= 12.0
            )
        ]

        if not protein_pool:
            return None

        protein_pool.sort(key=lambda it: _pool_sort_key(it, prefer_protein=True))
        chosen_protein = protein_pool[0]
        used_codes = {(chosen_protein.get("foodCode") or "").upper()}

        carb_pool = [it for it in carb_pool if (it.get("foodCode") or "").upper() not in used_codes]
        carb_pool.sort(key=lambda it: _pool_sort_key(it))
        chosen_carb = carb_pool[0] if carb_pool else None
        if chosen_carb:
            used_codes.add((chosen_carb.get("foodCode") or "").upper())

        veg_pool = [it for it in veg_pool if (it.get("foodCode") or "").upper() not in used_codes]
        veg_pool.sort(key=lambda it: _pool_sort_key(it))
        chosen_veg = veg_pool[0] if veg_pool else None

        chosen_parts = [p for p in (chosen_protein, chosen_carb, chosen_veg) if p is not None]
        if len(chosen_parts) < 2:
            return None

        target_kcal = max(250.0, float(ctx.targetMealKcal or 480.0))
        fitness_goal = (ctx.fitnessGoal or "LOSE_WEIGHT").upper()
        goal_vn = self._humanize_goal(fitness_goal)

        # Allocate realistic gram portions scaled to targetMealKcal
        p_kcal_100 = max(40.0, float(chosen_protein.get("kcalPer100g", 150.0)))
        p_share = 0.50 if fitness_goal == "LOSE_WEIGHT" else 0.44
        p_weight = max(110.0, min(200.0, round((target_kcal * p_share) / p_kcal_100 * 100.0 / 10.0) * 10.0))

        veg_weight = 0.0
        if chosen_veg is not None:
            veg_code = (chosen_veg.get("foodCode") or "").upper()
            veg_weight = 70.0 if veg_code == "AVOCADO" else (150.0 if fitness_goal == "LOSE_WEIGHT" else 120.0)

        carb_weight = 0.0
        if chosen_carb is not None:
            used_kcal = (p_kcal_100 * p_weight / 100.0) + (
                float(chosen_veg.get("kcalPer100g", 35.0)) * veg_weight / 100.0 if chosen_veg else 0.0
            )
            rem_for_carb = max(80.0, target_kcal - used_kcal)
            c_kcal_100 = max(40.0, float(chosen_carb.get("kcalPer100g", 100.0)))
            max_carb = 180.0 if fitness_goal == "LOSE_WEIGHT" else 240.0
            carb_weight = max(90.0, min(max_carb, round((rem_for_carb / c_kcal_100 * 100.0) / 10.0) * 10.0))

        def _scale_component(raw_item: Dict[str, Any], weight_g: float, role_label: str) -> RAGRecommendedDish:
            factor = weight_g / 100.0
            kcal = round(float(raw_item.get("kcalPer100g", 0.0)) * factor, 1)
            prot = round(float(raw_item.get("proteinPer100g", 0.0)) * factor, 1)
            carb = round(float(raw_item.get("carbPer100g", 0.0)) * factor, 1)
            fat = round(float(raw_item.get("fatPer100g", 0.0)) * factor, 1)
            density = max(0.1, float(raw_item.get("densityGramsPerCm3", 1.0) or 1.0))
            return RAGRecommendedDish(
                foodCode=raw_item.get("foodCode", ""),
                displayName=raw_item.get("displayName", ""),
                category=raw_item.get("category", "Eat Clean"),
                foodType="ATOMIC_INGREDIENT",
                densityGramsPerCm3=density,
                suggestedWeightG=round(weight_g, 1),
                suggestedVolumeCm3=round(weight_g / density, 1),
                estimatedKcal=kcal,
                proteinG=prot,
                carbG=carb,
                fatG=fat,
                emoji=raw_item.get("emoji", "🥗"),
                iconType=raw_item.get("iconType", "salad"),
                iconBgColor=raw_item.get("iconBgColor", "#E6F4EA"),
                iconColor=raw_item.get("iconColor", "#137333"),
                matchScore=round(float(raw_item.get("score", 0.90)), 2),
                suitabilityNote=f"{role_label}: {weight_g:.0f}g ({kcal:.0f} kcal, {prot:.1f}g đạm).",
            )

        components: List[RAGRecommendedDish] = [_scale_component(chosen_protein, p_weight, "Đạm nạc")]
        if chosen_carb is not None:
            components.append(_scale_component(chosen_carb, carb_weight, "Tinh bột sạch"))
        if chosen_veg is not None:
            veg_role = "Chất béo tốt" if (chosen_veg.get("foodCode") or "").upper() == "AVOCADO" else "Rau xanh chất xơ"
            components.append(_scale_component(chosen_veg, veg_weight, veg_role))

        total_w = round(sum(c.suggestedWeightG for c in components), 1)
        total_v = round(sum(c.suggestedVolumeCm3 for c in components), 1)
        total_kcal = round(sum(c.estimatedKcal for c in components), 1)
        total_p = round(sum(c.proteinG for c in components), 1)
        total_c = round(sum(c.carbG for c in components), 1)
        total_f = round(sum(c.fatG for c in components), 1)

        # Score the combo fairly on calorie proximity, protein adequacy, and clinical cleanliness
        kcal_score = max(0.0, 1.0 - abs(total_kcal - target_kcal) / max(120.0, target_kcal))
        protein_score = min(1.0, total_p / max(15.0, float(ctx.targetMealProteinG or 25.0)))
        total_risks = sum(
            len(health_set.intersection(self._get_condition_risks_for_item(p)))
            for p in chosen_parts
        )
        combo_score = (
            (0.42 * kcal_score)
            + (0.34 * protein_score)
            + 0.24  # balanced 3-group Eat Clean plate bonus for LOSE_WEIGHT / GAIN_WEIGHT
            - (0.30 * total_risks)
        )
        combo_score = max(0.10, min(0.99, round(combo_score, 4)))

        short_names = [c.displayName.split("(")[0].strip() for c in components]
        combo_title = "Combo Eat Clean: " + " + ".join(short_names)
        combo_summary = RAGRecommendedDish(
            foodCode="COMBO_EAT_CLEAN_BALANCED",
            displayName=combo_title,
            category="Eat Clean",
            foodType="EAT_CLEAN_COMBO",
            densityGramsPerCm3=round(total_w / max(1.0, total_v), 2),
            suggestedWeightG=total_w,
            suggestedVolumeCm3=total_v,
            estimatedKcal=total_kcal,
            proteinG=total_p,
            carbG=total_c,
            fatG=total_f,
            emoji="🥗",
            iconType="salad",
            iconBgColor="#E6F4EA",
            iconColor="#137333",
            matchScore=round(combo_score, 2),
            suitabilityNote=(
                f"Đĩa ăn Eat Clean cân bằng {len(components)} nhóm chất ({total_w:.0f}g | {total_kcal:.0f} kcal | "
                f"{total_p:.1f}g đạm) tối ưu cho mục tiêu {goal_vn}."
            ),
        )
        return combo_summary, components, combo_score

    def _select_healthy_models(self) -> List[str]:
        now = time.monotonic()
        healthy: List[str] = []
        cooled: List[Tuple[float, str]] = []
        for model in self.DEFAULT_RECOMMENDER_MODELS:
            until = self._model_cooldowns.get(model, 0.0)
            if until <= now:
                self._model_cooldowns.pop(model, None)
                healthy.append(model)
            else:
                cooled.append((until, model))
        if healthy:
            return healthy
        cooled.sort(key=lambda item: item[0])
        return [m for _, m in cooled[:1]]

    def _mark_model_cooldown(self, model: str, reason: str):
        self._model_cooldowns[model] = time.monotonic() + self.MODEL_COOLDOWN_SECONDS
        logger.warning(f"⏸️ [RAG-RECOMMENDER] Model '{model}' cooled down {self.MODEL_COOLDOWN_SECONDS:.0f}s ({reason})")

    def _call_gemini_rag(
        self,
        ctx: UserContextDTO,
        dishes: List[RAGRecommendedDish],
        recommendation_type: str = "SINGLE_DISH",
        combo_items: Optional[List[RAGRecommendedDish]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        try:
            self._load_env_if_needed()
            api_key = self.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                logger.debug("[GEMINI RAG] No GEMINI_API_KEY found. Falling back to local clinical synthesizer.")
                return None, None

            dish_summaries = [
                f"- {d.displayName}: {d.estimatedKcal:.0f} kcal, {d.proteinG:.1f}g đạm, {d.carbG:.1f}g tinh bột, {d.fatG:.1f}g chất béo (khẩu phần {d.suggestedWeightG:.0f}g)"
                for d in dishes
            ]
            if recommendation_type == "EAT_CLEAN_COMBO" and combo_items:
                parts_str = ", ".join(
                    f"{c.displayName} ({c.suggestedWeightG:.0f}g - {c.estimatedKcal:.0f} kcal, {c.proteinG:.1f}g đạm)"
                    for c in combo_items
                )
                dish_summaries[0] += f"\n  Chi tiết đĩa Eat Clean: {parts_str}"

            dishes_str = "\n".join(dish_summaries)

            user_label = self._humanize_username(ctx.username)
            goal_vn = self._humanize_goal(ctx.fitnessGoal)
            meal_vn = self._humanize_meal(ctx.targetMealType)
            health_list = self._humanize_health_conditions(ctx.healthConditions)
            allergy_list = self._humanize_allergies(ctx.allergies)

            clinical_lines = []
            if ctx.todayConsumedProteinG > 0 or ctx.dailyProteinTargetG:
                target_p = ctx.dailyProteinTargetG or round(ctx.weightKg * 1.6, 1)
                clinical_lines.append(
                    f"Macro đã nạp hôm nay: {ctx.todayConsumedProteinG:.1f}/{target_p:.0f}g đạm, "
                    f"{ctx.todayConsumedCarbG:.1f}g tinh bột, {ctx.todayConsumedFatG:.1f}g béo."
                )
            if ctx.recentMealNames:
                clinical_lines.append(
                    f"Các món người dùng vừa ăn gần đây (kể cả món ngoài DB): {', '.join(ctx.recentMealNames[:5])}."
                )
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
                f"- Giải thích vì sao phương án đầu tiên là lựa chọn tối ưu cho {meal_vn} dựa trên calo/đạm còn lại, món vừa ăn gần đây, mục tiêu và hồ sơ sức khỏe.\n"
                f"- Chỉ nhắc tới các món có trong danh sách trên, tuyệt đối không bịa thêm món ngoài danh sách.\n"
                f"- Không dùng tiêu đề Markdown (###), không dùng mã tiếng Anh thô như MAINTAIN/LOSE_WEIGHT/DINNER, không chào kiểu 'Chào admin'."
            )

            payload = {
                "contents": [{"parts": [{"text": prompt_text}]}],
                "generationConfig": {
                    "temperature": 0.35,
                    "maxOutputTokens": 400,
                },
            }

            deadline = time.monotonic() + self.TOTAL_LLM_BUDGET_SECONDS
            models_to_try = self._select_healthy_models()

            with httpx.Client(timeout=self.PER_MODEL_TIMEOUT_SECONDS) as client:
                for model in models_to_try:
                    remaining_budget = deadline - time.monotonic()
                    if remaining_budget <= 0.6:
                        logger.debug("[GEMINI RAG] Wall-clock budget exhausted; falling back to local synthesizer.")
                        break
                    per_req_timeout = min(self.PER_MODEL_TIMEOUT_SECONDS, remaining_budget)
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    try:
                        resp = client.post(
                            url,
                            json=payload,
                            headers={
                                "Content-Type": "application/json",
                                "x-goog-api-key": api_key,
                            },
                            timeout=per_req_timeout,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            candidates = data.get("candidates", [])
                            if candidates:
                                parts = candidates[0].get("content", {}).get("parts", [])
                                text = "".join(
                                    p.get("text", "")
                                    for p in parts
                                    if isinstance(p, dict) and not p.get("thought") and "text" in p
                                ).strip()
                                if text:
                                    return text, model
                        elif resp.status_code in (401, 403):
                            logger.warning(f"[GEMINI RAG] Auth error HTTP {resp.status_code}; aborting Gemini calls.")
                            return None, None
                        elif resp.status_code in (429, 500, 502, 503, 504):
                            self._mark_model_cooldown(model, f"HTTP {resp.status_code}")
                    except (httpx.TimeoutException, httpx.ConnectError) as ex:
                        self._mark_model_cooldown(model, type(ex).__name__)
                    except Exception as ex:
                        logger.debug(f"[GEMINI RAG] Model '{model}' exception: {type(ex).__name__}: {ex}")

            return None, None
        except Exception as e:
            logger.warning(f"Gemini RAG recommender request failed: {e}")
            return None, None

    def _synthesize_clinical_rationale(
        self,
        ctx: UserContextDTO,
        dishes: List[RAGRecommendedDish],
        recommendation_type: str = "SINGLE_DISH",
        combo_items: Optional[List[RAGRecommendedDish]] = None,
    ) -> str:
        goal_vn = self._humanize_goal(ctx.fitnessGoal)
        meal_vn = self._humanize_meal(ctx.targetMealType)
        allergy_list = self._humanize_allergies(ctx.allergies)
        allergy_suffix = (
            f" Khẩu phần đã được lọc an toàn, không chứa {', '.join(allergy_list)}."
            if allergy_list
            else ""
        )

        if not dishes:
            return f"Khuyến nghị {meal_vn} thanh đạm giàu chất xơ để duy trì mức năng lượng ổn định.{allergy_suffix}"

        top_dish = dishes[0]

        if recommendation_type == "EAT_CLEAN_COMBO" and combo_items:
            parts_desc = " + ".join(f"{c.displayName} ({c.suggestedWeightG:.0f}g)" for c in combo_items)
            return (
                f"Theo mục tiêu {goal_vn}, bạn còn khoảng {ctx.remainingKcalToday:.0f} kcal hôm nay. "
                f"Đĩa Eat Clean tối ưu cho {meal_vn} gồm {parts_desc} (tổng {top_dish.estimatedKcal:.0f} kcal, "
                f"{top_dish.proteinG:.1f}g đạm nạc) giúp cân bằng macro và giữ cảm giác no lâu.{allergy_suffix}"
            )

        if ctx.remainingKcalToday <= 150:
            return (
                f"Bạn đã nạp gần đủ hạn mức năng lượng trong ngày ({ctx.todayConsumedKcal:.0f}/{ctx.dailyCalorieGoal} kcal). "
                f"Khuyến nghị {meal_vn} nhẹ nhàng với {top_dish.displayName} ({top_dish.estimatedKcal:.0f} kcal) "
                f"để tránh dư thừa calo trước khi nghỉ ngơi.{allergy_suffix}"
            )

        return (
            f"Theo mục tiêu {goal_vn}, bạn còn lại {ctx.remainingKcalToday:.0f} kcal trong ngày. "
            f"Lựa chọn lý tưởng cho {meal_vn} là {top_dish.displayName} ({top_dish.estimatedKcal:.0f} kcal), "
            f"cung cấp {top_dish.proteinG:.1f}g đạm nạc hỗ trợ nuôi dưỡng cơ bắp và tạo cảm giác no lâu bền vững.{allergy_suffix}"
        )


# Global singleton recommender instance
recommender = NutriLensRAGRecommender()
