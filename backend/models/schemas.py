# backend/models/schemas.py
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class ProjectStatus(str, Enum):
    IDLE = "idle"
    CRAWLING = "crawling"
    VALIDATING = "validating"
    DEDUPLICATING = "deduplicating"
    INDEXING = "indexing"
    TRAINING = "training"
    READY = "ready"
    ERROR = "error"


class URLSourceBase(BaseModel):
    url: str
    title: Optional[str] = None
    priority: int = 0


class URLSourceCreate(URLSourceBase):
    pass


class URLSourceUpdate(BaseModel):
    url: Optional[str] = None
    title: Optional[str] = None
    priority: Optional[int] = None
    status: Optional[str] = None


class URLSourceResponse(URLSourceBase):
    id: int
    project_id: int
    status: str
    is_suggested: bool
    created_at: datetime

    class Config:
        from_attributes = True


class ProjectBase(BaseModel):
    name: str
    description: Optional[str] = None
    topic: str = Field(..., description="Topic/domain the SLM will specialize in")
    domain_type: Optional[str] = "general"
    system_prompt: Optional[str] = None


class ProjectCreate(ProjectBase):
    llm_model: Optional[str] = "qwen2.5:7b"
    slm_model: Optional[str] = "unsloth/Llama-3.2-1B-Instruct"


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    topic: Optional[str] = None
    domain_type: Optional[str] = None
    llm_model: Optional[str] = None
    slm_model: Optional[str] = None
    system_prompt: Optional[str] = None


class ProjectResponse(ProjectBase):
    id: int
    status: ProjectStatus
    progress: float
    current_stage: str
    llm_model: str
    slm_model: str
    custom_slm_path: Optional[str]
    created_at: datetime
    updated_at: datetime
    urls: List[URLSourceResponse] = []

    class Config:
        from_attributes = True


class ModelPullRequest(BaseModel):
    model_name: str
    model_type: str = Field(..., pattern="^(llm|slm)$")


class ModelInfo(BaseModel):
    name: str
    size: Optional[str] = None
    description: Optional[str] = None
    installed: bool = False
    progress: Optional[float] = None


class CrawlRequest(BaseModel):
    project_id: int
    max_pages: int = Field(default=50, ge=1, le=500)
    use_llm_suggestions: bool = True
    deduplicate: bool = True
    dedup_threshold: float = Field(default=0.85, ge=0.5, le=0.99)
    use_llm_merge: bool = False


class TrainingRequest(BaseModel):
    project_id: int
    epochs: int = Field(default=3, ge=1, le=10)
    learning_rate: float = Field(default=2e-4)
    use_dpo: bool = False
    dpo_negative_strategy: str = Field(
        default="adversarial",
        description="adversarial | shuffled | truncated"
    )


class ChatRequest(BaseModel):
    project_id: int
    message: str
    session_id: Optional[str] = None
    use_rag: bool = True
    use_kg: bool = True


class ChatResponse(BaseModel):
    response: str
    sources: List[Dict[str, Any]]
    session_id: str


class ProgressUpdate(BaseModel):
    project_id: int
    stage: str
    progress: float
    message: str
    details: Optional[Dict[str, Any]] = None
