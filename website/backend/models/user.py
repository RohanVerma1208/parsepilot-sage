from pydantic import BaseModel, EmailStr, Field
from typing import Optional
from datetime import datetime

# ✅ This class defines how a User looks inside MongoDB
class UserInDB(BaseModel):
    id: Optional[str] = Field(default=None, alias="_id")  # Mongo _id maps to id
    email: EmailStr
    username: Optional[str] = None
    password_hash: str
    is_active: bool = True
    is_verified: bool = False
    created_at: datetime = datetime.utcnow()

    class Config:
        # Let Pydantic accept Mongo’s _id and convert ObjectId → str
        allow_population_by_field_name = True
        arbitrary_types_allowed = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

# ✅ This class defines how user data is returned to frontend (safe)
class UserPublic(BaseModel):
    id: str
    email: EmailStr
    username: Optional[str] = None
    is_active: bool = True

    class Config:
        orm_mode = True
