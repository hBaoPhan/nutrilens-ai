# ai-service/tests/test_rag_recommender.py
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app

@pytest.mark.anyio
async def test_rag_meal_recommendation():
    payload = {
        "userContext": {
            "userId": 2,
            "username": "user1",
            "fitnessGoal": "LOSE_WEIGHT",
            "weightKg": 65.0,
            "heightCm": 170.0,
            "dailyCalorieGoal": 2000,
            "todayConsumedKcal": 1350.0,
            "remainingKcalToday": 650.0,
            "targetMealType": "DINNER",
            "targetMealKcal": 500.0,
            "targetMealProteinG": 25.0,
            "alreadyEatenFoods": ["RICE_WHITE_COOKED"]
        },
        "candidateFoods": [
            {
                "foodCode": "GRILLED_CHICKEN_BREAST",
                "displayName": "Ức Gà Nướng Rau Củ Cầu Vồng",
                "category": "Dinner",
                "foodType": "COMPOSITE_DISH",
                "densityGramsPerCm3": 0.9655,
                "servingWeightG": 280.0,
                "kcalPer100g": 135.71,
                "proteinPer100g": 15.71,
                "carbPer100g": 6.43,
                "fatPer100g": 5.0,
                "emoji": "🍗",
                "iconType": "meat",
                "iconBgColor": "#E8F8ED",
                "iconColor": "#27AE60"
            },
            {
                "foodCode": "SALMON_STEAK",
                "displayName": "Cá Hồi Nướng Măng Tây",
                "category": "Dinner",
                "foodType": "COMPOSITE_DISH",
                "densityGramsPerCm3": 1.1538,
                "servingWeightG": 300.0,
                "kcalPer100g": 193.33,
                "proteinPer100g": 14.0,
                "carbPer100g": 2.67,
                "fatPer100g": 9.33,
                "emoji": "🥩",
                "iconType": "salad",
                "iconBgColor": "#FFEFE6",
                "iconColor": "#F37340"
            }
        ]
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/recommendations/rag-suggest", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "SUCCESS"
        assert data["mealType"] == "DINNER"
        assert len(data["recommendedDishes"]) >= 1
        assert "aiReasoningSummary" in data
        assert len(data["aiReasoningSummary"]) > 10
        assert data["recommendedDishes"][0]["foodCode"] in ["GRILLED_CHICKEN_BREAST", "SALMON_STEAK"]


@pytest.mark.anyio
async def test_rag_meal_recommendation_respects_allergies_and_health_conditions(monkeypatch):
    from app.rag_recommender import recommender

    monkeypatch.setattr(recommender, "_call_gemini_rag", lambda ctx, dishes: None)

    payload = {
        "userContext": {
            "userId": 2,
            "username": "admin",
            "fitnessGoal": "LOSE_WEIGHT",
            "weightKg": 68.0,
            "heightCm": 172.0,
            "dailyCalorieGoal": 1900,
            "todayConsumedKcal": 1200.0,
            "remainingKcalToday": 700.0,
            "targetMealType": "DINNER",
            "targetMealKcal": 500.0,
            "targetMealProteinG": 28.0,
            "alreadyEatenFoods": [],
            "healthConditions": ["DIABETES"],
            "allergies": ["SEAFOOD"]
        },
        "candidateFoods": [
            {
                "foodCode": "SALMON_STEAK",
                "displayName": "Cá Hồi Nướng Măng Tây",
                "category": "Dinner",
                "foodType": "COMPOSITE_DISH",
                "densityGramsPerCm3": 1.15,
                "servingWeightG": 280.0,
                "kcalPer100g": 180.0,
                "proteinPer100g": 20.0,
                "carbPer100g": 2.0,
                "fatPer100g": 9.0,
            },
            {
                "foodCode": "GRILLED_CHICKEN_BREAST",
                "displayName": "Ức Gà Nướng Rau Củ",
                "category": "Dinner",
                "foodType": "COMPOSITE_DISH",
                "densityGramsPerCm3": 0.96,
                "servingWeightG": 260.0,
                "kcalPer100g": 140.0,
                "proteinPer100g": 18.0,
                "carbPer100g": 6.0,
                "fatPer100g": 4.0,
            }
        ]
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/recommendations/rag-suggest", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "SUCCESS"
        assert data["modelSource"] == "AI_RAG_CLINICAL_SYNTHESIZER"
        dish_codes = [d["foodCode"] for d in data["recommendedDishes"]]
        assert dish_codes == ["GRILLED_CHICKEN_BREAST"]
        assert "LOSE_WEIGHT" not in data["recommendedDishes"][0]["suitabilityNote"]
        assert "hải sản" in data["aiReasoningSummary"].lower()
