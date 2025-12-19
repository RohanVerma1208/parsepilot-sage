# db.py
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import os

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "parsepilot_db")

if not MONGO_URI:
    raise RuntimeError("MONGO_URI missing in .env")

client = AsyncIOMotorClient(MONGO_URI)
db = client[DB_NAME]

users_coll = db["users"]
