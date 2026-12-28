import os
import certifi
from datetime import datetime, timezone
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "shrimpvision")
client = MongoClient(MONGO_URI, tlsCAFile=certifi.where())
db = client[MONGO_DB_NAME]
screenings_col = db["screenings"]


def save_screening(record: dict) -> str:
    doc = {
        **record,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    result = screenings_col.insert_one(doc)
    return str(result.inserted_id)


def get_history(limit: int = 20) -> list[dict]:
    cursor = screenings_col.find({}, {"_id": 1, "created_at": 1, "filename": 1, "prediction": 1, "water_analysis": 1, "health_profile": 1, "sources": 1}).sort("created_at", -1).limit(limit)
    items = []
    for doc in cursor:
        doc["id"] = str(doc.pop("_id"))
        items.append(doc)
    return items