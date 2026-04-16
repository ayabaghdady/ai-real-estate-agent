from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from typing import Optional, List
import pandas as pd
import joblib
import json

app = FastAPI(title="AI Real Estate Agent")

# =========================
# Load model and stats
# =========================
model = joblib.load("artifacts/best_model.joblib")

with open("artifacts/summary_stats.json", "r") as f:
    stats = json.load(f)

# =========================
# OpenRouter client
# =========================
OPENROUTER_API_KEY = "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"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

# =========================
# Pydantic models
# =========================
class HouseFeatures(BaseModel):
    Gr_Liv_Area: float
    Bedroom_AbvGr: int
    Full_Bath: int
    Neighborhood: str
    Overall_Qual: int
    Garage_Cars: int
    Year_Built: int
    Lot_Area: float
    House_Style: str
    Exter_Qual: str


class QueryInput(BaseModel):
    query: str


class ExtractedFeatures(BaseModel):
    Gr_Liv_Area: Optional[float] = None
    Bedroom_AbvGr: Optional[int] = None
    Full_Bath: Optional[int] = None
    Neighborhood: Optional[str] = None
    Overall_Qual: Optional[int] = None
    Garage_Cars: Optional[int] = None
    Year_Built: Optional[int] = None
    Lot_Area: Optional[float] = None
    House_Style: Optional[str] = None
    Exter_Qual: Optional[str] = None

    extracted_fields: List[str]
    missing_fields: List[str]
    completeness_score: float


# =========================
# Prompt
# =========================
prompt_v1 = """
You are an information extraction system for a real estate pricing app.

Extract property features from the user's natural language description.

Rules:
1. Only extract values explicitly stated or strongly implied.
2. Do not invent missing values.
3. If a value is unknown, return null.
4. Return valid JSON only.
5. Use these keys exactly:
   Gr_Liv_Area, Bedroom_AbvGr, Full_Bath, Neighborhood, Overall_Qual,
   Garage_Cars, Year_Built, Lot_Area, House_Style, Exter_Qual,
   extracted_fields, missing_fields, completeness_score
"""

# =========================
# Helper functions
# =========================
def simple_interpretation(price, stats):
    q1 = stats["price_q1"]
    q3 = stats["price_q3"]

    if price < q1:
        level = "low"
    elif price > q3:
        level = "high"
    else:
        level = "average"

    return f"The predicted price is {price:.0f}. This is {level} compared to the market."


def extract_features(user_query):
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {"role": "system", "content": prompt_v1},
            {"role": "user", "content": user_query}
        ],
        temperature=0
    )

    raw_output = response.choices[0].message.content
    cleaned = raw_output.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        cleaned = cleaned.replace("json", "", 1).strip()

    data = json.loads(cleaned)
    validated = ExtractedFeatures(**data)
    return validated


def get_missing_fields(extracted):
    required = [
        "Gr_Liv_Area",
        "Bedroom_AbvGr",
        "Full_Bath",
        "Neighborhood",
        "Overall_Qual",
        "Garage_Cars",
        "Year_Built",
        "Lot_Area",
        "House_Style",
        "Exter_Qual"
    ]
    return [field for field in required if getattr(extracted, field) is None]


# =========================
# Routes
# =========================
@app.get("/")
def root():
    return {"message": "AI Real Estate Agent API is running"}


@app.post("/predict")
def predict(features: HouseFeatures):
    input_dict = {
        "Gr Liv Area": features.Gr_Liv_Area,
        "Bedroom AbvGr": features.Bedroom_AbvGr,
        "Full Bath": features.Full_Bath,
        "Neighborhood": features.Neighborhood,
        "Overall Qual": features.Overall_Qual,
        "Garage Cars": features.Garage_Cars,
        "Year Built": features.Year_Built,
        "Lot Area": features.Lot_Area,
        "House Style": features.House_Style,
        "Exter Qual": features.Exter_Qual,
    }

    input_df = pd.DataFrame([input_dict])
    prediction = float(model.predict(input_df)[0])
    interpretation = simple_interpretation(prediction, stats)

    return {
        "status": "success",
        "input": input_dict,
        "prediction": prediction,
        "interpretation": interpretation
    }


@app.post("/predict-from-text")
def predict_from_text(user_input: QueryInput):
    extracted = extract_features(user_input.query)

    missing = get_missing_fields(extracted)

    if missing:
        return {
            "status": "missing_fields",
            "query": user_input.query,
            "extracted_features": extracted.model_dump(),
            "missing_fields": missing,
            "message": "Some features are missing. Please fill them manually before prediction."
        }

    input_dict = {
        "Gr Liv Area": extracted.Gr_Liv_Area,
        "Bedroom AbvGr": extracted.Bedroom_AbvGr,
        "Full Bath": extracted.Full_Bath,
        "Neighborhood": extracted.Neighborhood,
        "Overall Qual": extracted.Overall_Qual,
        "Garage Cars": extracted.Garage_Cars,
        "Year Built": extracted.Year_Built,
        "Lot Area": extracted.Lot_Area,
        "House Style": extracted.House_Style,
        "Exter Qual": extracted.Exter_Qual,
    }

    input_df = pd.DataFrame([input_dict])
    prediction = float(model.predict(input_df)[0])
    interpretation = simple_interpretation(prediction, stats)

    return {
        "status": "success",
        "query": user_input.query,
        "extracted_features": extracted.model_dump(),
        "prediction": prediction,
        "interpretation": interpretation
    }