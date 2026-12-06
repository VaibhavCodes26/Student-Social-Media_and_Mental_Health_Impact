from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "Mental_Health_model.pkl")

app = FastAPI(title="Student Mental Health Signal")


class StudentData(BaseModel):
    age: int = Field(ge=10, le=100)
    gender: Literal["Male", "Female"]
    country: str = Field(min_length=1)
    academic_level: Literal["High School", "Undergraduate", "Graduate"]
    most_used_platform: Literal[
        "Facebook",
        "LinkedIn",
        "Instagram",
        "Snapchat",
        "Twitter",
        "YouTube",
        "TikTok",
        "LINE",
        "KakaoTalk",
        "VKontakte",
        "WhatsApp",
        "WeChat",
    ]
    purpose_of_use: Literal["Networking", "Entertainment", "Education", "News"]
    avg_daily_usage_hours: float = Field(ge=0, le=24)
    daily_unlocks: int = Field(ge=0)
    study_hours: float = Field(ge=0, le=24)
    physical_activity_hours: float = Field(ge=0, le=24)
    sleep_hours_per_night: float = Field(ge=0, le=24)
    stress_level: Literal["Medium", "Low", "Very High", "High"]


class PredictionResponse(BaseModel):
    predicted_mental_health_score: float


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css", include_in_schema=False)
def stylesheet() -> FileResponse:
    return FileResponse(BASE_DIR / "style.css", media_type="text/css")


@app.get("/script.js", include_in_schema=False)
def frontend_script() -> FileResponse:
    return FileResponse(BASE_DIR / "script.js", media_type="application/javascript")


top_countries = {
    "Other",
    "India",
    "USA",
    "Canada",
    "Australia",
    "UK",
    "Germany",
    "Mexico",
    "Turkey",
    "France",
}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: StudentData) -> PredictionResponse:
    country_group = data.country if data.country in top_countries else "Other"
    input_row = pd.DataFrame(
        [
            {
                "Study_Hours": data.study_hours,
                "Age": data.age,
                "Avg_Daily_Usage_Hours": data.avg_daily_usage_hours,
                "Daily_Unlocks": data.daily_unlocks,
                "Sleep_Hours_Per_Night": data.sleep_hours_per_night,
                "Physical_Activity_Hours": data.physical_activity_hours,
                "Stress_Level": data.stress_level,
                "Gender": data.gender,
                "Academic_Level": data.academic_level,
                "Most_Used_Platform": data.most_used_platform,
                "Purpose_Of_Use": data.purpose_of_use,
                "Grouped countries": country_group,
            }
        ]
    )
    prediction = model.predict(input_row)[0]
    return PredictionResponse(predicted_mental_health_score=float(prediction))
