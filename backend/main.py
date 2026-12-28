import shutil
import sys
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# Allow imports from root project folders (ml/, rag/, backend/)
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "ml"))
sys.path.insert(0, str(ROOT_DIR / "rag"))
sys.path.insert(0, str(ROOT_DIR / "backend"))

from database import get_history, save_screening
from water_analyzer import analyze_water

app = FastAPI(title="ShrimpVision API")

# Allow React (Vite dev server) and deployed frontend to call this API
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    os.getenv("FRONTEND_URL", ""),
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in ALLOWED_ORIGINS if o],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "service": "ShrimpVision API"}


@app.post("/analyze")
async def analyze_shrimp(
    image: UploadFile = File(...),
    ph: float = Form(...),
    salinity: float = Form(...),
    hardness: float = Form(...),
    ammonia: float = Form(...),
    nitrite: float = Form(...),
    dissolved_oxygen: float = Form(...),
):
    from predict import predict_image
    from rag_pipeline import generate_health_profile

    suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(image.file, tmp)
            tmp_path = tmp.name

        # 1. CNN visual screening
        prediction = predict_image(tmp_path)

        # 2. Water-quality analysis
        water_params = {
            "ph": ph,
            "salinity": salinity,
            "hardness": hardness,
            "ammonia": ammonia,
            "nitrite": nitrite,
            "dissolved_oxygen": dissolved_oxygen,
        }
        water_analysis = analyze_water(water_params)

        # 3. RAG + Gemini health profile
        rag_result = generate_health_profile(prediction, water_analysis)

        record = {
            "filename": image.filename,
            "prediction": prediction,
            "water_params": water_params,
            "water_analysis": water_analysis,
            "health_profile": rag_result["health_profile"],
            "sources": rag_result["sources"],
        }

        # 4. Save to MongoDB
        record_id = save_screening(record)
        return {"id": record_id, **record}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink()


@app.get("/history")
def history(limit: int = 20):
    try:
        return {"items": get_history(limit=limit)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))