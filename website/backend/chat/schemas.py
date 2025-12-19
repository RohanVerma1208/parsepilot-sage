# website/backend/chat/schemas.py
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from datetime import datetime

class UploadResponse(BaseModel):
    session_id: str
    title: str
    status: str
    created_at: datetime

class StatusResponse(BaseModel):
    session_id: str
    status: str
    progress: int
    error_msg: Optional[str] = None

class SessionListItem(BaseModel):
    # expose `id`, accept Mongo `_id`
    id: str = Field(alias="_id")
    # the sidebar needs the real session id to open the chat
    session_id: str = Field(alias="sessionId")
    title: str
    status: str
    progress: int
    # make these optional to avoid 500 if missing/None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    # Pydantic v2 config
    model_config = ConfigDict(populate_by_name=True)

class ChatSessionOut(BaseModel):
    id: str = Field(alias="_id")
    sessionId: str
    title: str
    updatedAt: datetime
    createdAt: datetime
    overview_path: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True)
