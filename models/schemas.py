from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List, Literal, Dict, Any
from datetime import datetime


# -------------------- AUTH --------------------

class SignUp(BaseModel):
    email: EmailStr = Field(..., description="User email for sign up")
    password: str = Field(..., min_length=6, description="Password (min 6 characters)")


class SignIn(BaseModel):
    email: EmailStr = Field(..., description="User email for login")
    password: str = Field(..., description="Password")


# -------------------- CHAT --------------------

class Message(BaseModel):
    id: int
    role: Literal["user", "assistant", "system"]
    text: str
    created_at: datetime
    run_id: Optional[str] = None


class ChatRequest(BaseModel):
    session_id: str
    question: str


# -------------------- DATASET --------------------

class DatasetProfile(BaseModel):
    dataset_id: str
    schema_signature: str
    columns: List[Dict[str, Any]]  # [{ "name": str, "dtype": str, "tags": Optional[List[str]] }]
    stats: Dict[str, Any] = Field(default_factory=dict)


# -------------------- PIPELINE RESULT --------------------

class RunResult(BaseModel):
    ok: bool
    artifacts: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    code: Optional[str] = None
