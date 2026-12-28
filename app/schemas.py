# ai-service/app/schemas.py
from pydantic import BaseModel, Field
from typing import List, Optional, Any

class NormalizedPoint(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0, description="Normalized X coordinate in [0, 1]")
    y: float = Field(..., ge=0.0, le=1.0, description="Normalized Y coordinate in [0, 1]")

class InlineNutritionEstimate(BaseModel):
    densityGramsPerCm3: float = Field(default=1.0, ge=0.25, le=1.5)
    kcalPer100g: float = Field(..., ge=0.0, le=900.0)
    proteinPer100g: float = Field(default=0.0, ge=0.0, le=100.0)
    carbPer100g: float = Field(default=0.0, ge=0.0, le=100.0)
    fatPer100g: float = Field(default=0.0, ge=0.0, le=100.0)
    estimatedWeightGrams: Optional[float] = Field(default=None, ge=5.0, le=3000.0)


class SegmentedFoodItem(BaseModel):
    foodCode: str = Field(..., description="Standardized food code identifier")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    polygonNormalized: List[List[float]] = Field(..., description="List of [x, y] coordinates forming 2D contour")
    boundingBox: List[float] = Field(..., description="[x_min, y_min, x_max, y_max]")
    estimatedVolumeCm3: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Estimated 3D food volume in cubic centimeters (cm3)"
    )
    footprintAreaCm2: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Estimated real-world food footprint area on the table plane in cm2"
    )
    estimatedHeightCm: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Estimated average or effective height above the table plane in cm"
    )
    estimationSource: str = Field(
        default="CATALOG_DEFAULT",
        description="Measurement tier: AR_LIDAR_DEPTH | AR_CORE_DEPTH | AR_PLANE_DEPTH_ANYTHING | AR_PLANE_GEOMETRIC | CATALOG_DEFAULT"
    )
    measurementConfidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence score of the 3D volumetric measurement"
    )
    recognitionSource: str = Field(
        default="YOLO_CATALOG",
        description="Recognition engine source: YOLO_CATALOG | GEMINI_CATALOG | GEMINI_EXTERNAL"
    )
    displayName: Optional[str] = Field(
        default=None,
        max_length=150,
        description="Human-readable Vietnamese dish name (populated especially for GEMINI_EXTERNAL dishes)"
    )
    category: Optional[str] = Field(
        default=None,
        max_length=40,
        description="Suggested category: Breakfast | Lunch | Dinner | Snack"
    )
    foodType: Optional[str] = Field(
        default=None,
        max_length=40,
        description="COMPOSITE_DISH | ATOMIC_INGREDIENT"
    )
    isExternalDish: bool = Field(
        default=False,
        description="True when dish is outside canonical DB catalog and estimated via Gemini Vision"
    )
    inlineNutrition: Optional[InlineNutritionEstimate] = Field(
        default=None,
        description="AI-estimated nutrition per 100g & density for external dishes not in food_densities"
    )
    allergenTags: List[str] = Field(
        default_factory=list,
        description="Detected clinical allergen codes: SEAFOOD, CRUSTACEAN, FISH, MOLLUSK, PEANUT, EGG, DAIRY, SOY, GLUTEN, SESAME, TREE_NUT"
    )
    conditionRisks: List[str] = Field(
        default_factory=list,
        description="Detected clinical condition risks: DIABETES, GOUT, HYPERTENSION, DYSLIPIDEMIA, GASTRITIS"
    )
    allergenPresence: Optional[dict] = Field(
        default=None,
        description="Optional per-allergen presence map: CONTAINS | HIDDEN_SAUCE | MAY_CONTAIN"
    )
    visualAllergenNotes: Optional[str] = Field(
        default=None,
        max_length=300,
        description="Visual inspection note from Gemini Vision regarding visible allergens/toppings"
    )

class ArCameraIntrinsics(BaseModel):
    fx: float = Field(..., gt=0.0, description="Horizontal focal length in pixels")
    fy: float = Field(..., gt=0.0, description="Vertical focal length in pixels")
    cx: float = Field(..., ge=0.0, description="Principal point X in pixels")
    cy: float = Field(..., ge=0.0, description="Principal point Y in pixels")
    width: int = Field(..., gt=0, description="Reference RGB image width in pixels")
    height: int = Field(..., gt=0, description="Reference RGB image height in pixels")

class ArTablePlane(BaseModel):
    normal: List[float] = Field(..., min_length=3, max_length=3, description="Unit normal [nx, ny, nz] in camera space")
    distanceMeters: float = Field(..., gt=0.05, lt=5.0, description="Perpendicular distance from camera optical center to table plane (m)")

class ArCaptureMetadata(BaseModel):
    mode: str = Field(
        default="AR_PLANE_ONLY",
        description="Capture source mode: AR_LIDAR_DEPTH | AR_CORE_DEPTH | AR_PLANE_ONLY | CAMERA_2D"
    )
    intrinsics: Optional[ArCameraIntrinsics] = None
    tablePlane: Optional[ArTablePlane] = None
    cropRect: Optional[List[float]] = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Optional [x, y, w, h] crop applied to the RGB image relative to intrinsics frame"
    )
    depthScaleMeters: float = Field(
        default=0.001,
        gt=0.0,
        description="Meters per depth-map unit (default 0.001 = 1 millimeter per uint16 unit)"
    )
    tiltDeg: Optional[float] = Field(default=None, ge=0.0, le=90.0)
    distanceToCenterMeters: Optional[float] = Field(default=None, gt=0.0, lt=5.0)

class SegmentationResponse(BaseModel):
    status: str = Field("SUCCESS", description="Operation status")
    totalComponentsDetected: int = Field(..., ge=0)
    itemCounts: Optional[dict] = Field(
        default_factory=dict,
        description="Summary counts of detected instances per food code, e.g. {'BOILED_EGG': 2}"
    )
    items: List[SegmentedFoodItem]
    allDetected: Optional[List[SegmentedFoodItem]] = Field(
        default=None,
        description="All candidates detected by YOLO model including low confidence (< 0.40)"
    )
    arMeasurementSummary: Optional[dict] = Field(
        default=None,
        description="Diagnostic summary of 3D AR volumetric estimation tier and calibration metrics"
    )
    recognitionEngine: str = Field(
        default="YOLO8",
        description="Primary recognition engine used: YOLO26 | YOLO8 | GEMINI_VISION_FALLBACK | HYBRID"
    )
    fallbackTriggered: bool = Field(
        default=False,
        description="True if Gemini Vision API fallback was invoked for this scan"
    )
    fallbackReason: Optional[str] = Field(
        default=None,
        description="Reason why Gemini Vision fallback was triggered (e.g. ZERO_DETECTIONS, LOW_CONFIDENCE, USER_FORCED)"
    )

# ==============================================================================
# RAG Meal Recommendation Schemas
# ==============================================================================

class UserContextDTO(BaseModel):
    userId: Optional[int] = None
    username: Optional[str] = "user1"
    fitnessGoal: str = "MAINTAIN"
    weightKg: float = 65.0
    heightCm: float = 170.0
    dailyCalorieGoal: int = 2000
    todayConsumedKcal: float = 0.0
    remainingKcalToday: float = 2000.0
    todayConsumedProteinG: float = 0.0
    todayConsumedCarbG: float = 0.0
    todayConsumedFatG: float = 0.0
    dailyProteinTargetG: Optional[float] = None
    targetMealType: str = "DINNER"
    targetMealKcal: float = 600.0
    targetMealProteinG: float = 25.0
    alreadyEatenFoods: List[str] = Field(default_factory=list)
    recentMealNames: List[str] = Field(default_factory=list)
    healthConditions: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)

class CandidateFoodDTO(BaseModel):
    foodCode: str
    displayName: str
    category: Optional[str] = "Dinner"
    foodType: Optional[str] = "COMPOSITE_DISH"
    densityGramsPerCm3: float = 1.0
    servingWeightG: float = 100.0
    kcalPer100g: float = 100.0
    proteinPer100g: float = 5.0
    carbPer100g: float = 10.0
    fatPer100g: float = 2.0
    allergenTags: List[str] = Field(default_factory=list)
    conditionRisks: List[str] = Field(default_factory=list)
    emoji: Optional[str] = "🍲"
    iconType: Optional[str] = "salad"
    iconBgColor: Optional[str] = "#FFEFE6"
    iconColor: Optional[str] = "#F37340"

class RAGRecommendationRequest(BaseModel):
    userContext: UserContextDTO
    candidateFoods: List[CandidateFoodDTO]

class RAGRecommendedDish(BaseModel):
    foodCode: str
    displayName: str
    category: Optional[str] = "Dinner"
    foodType: Optional[str] = "COMPOSITE_DISH"
    densityGramsPerCm3: float = 1.0
    suggestedWeightG: float = 100.0
    suggestedVolumeCm3: float = 100.0
    estimatedKcal: float
    proteinG: float
    carbG: float
    fatG: float
    emoji: Optional[str] = "🍲"
    iconType: Optional[str] = "salad"
    iconBgColor: Optional[str] = "#FFEFE6"
    iconColor: Optional[str] = "#F37340"
    matchScore: float = 0.95
    suitabilityNote: str

class RAGRecommendationResponse(BaseModel):
    status: str = "SUCCESS"
    mealType: str
    targetMealKcal: float
    remainingKcalToday: float
    aiReasoningSummary: str
    modelSource: str = "AI_RAG_CLINICAL_SYNTHESIZER"
    recommendationType: str = "SINGLE_DISH"
    recommendedDishes: List[RAGRecommendedDish] = Field(default_factory=list)
    comboItems: List[RAGRecommendedDish] = Field(default_factory=list)
    clinicalWarnings: List[str] = Field(default_factory=list)


# ==============================================================================
# RAG Chatbot Schemas
# ==============================================================================

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="User's query or message")
    conversationId: Optional[str] = Field(None, description="Client session or conversation UUID")
    stream: Optional[bool] = Field(False, description="Whether to stream response tokens via SSE")
    responseFormat: Optional[str] = Field(
        "markdown",
        pattern="^(markdown|plain)$",
        description="Preferred reply format: 'markdown' (light mobile markdown) or 'plain' (no markdown symbols)"
    )

class ChatResponse(BaseModel):
    reply: str
    conversationId: str
    modelSource: str
    retrievedChunks: List[dict] = []
    personalContext: dict = {}
    timestamp: str

class ChatHistoryItem(BaseModel):
    role: str
    content: str
    timestamp: str

class ChatHistoryResponse(BaseModel):
    conversationId: str
    username: str
    totalMessages: int = 0
    hasSummary: bool = False
    summary: str = ""
    messages: List[ChatHistoryItem]

