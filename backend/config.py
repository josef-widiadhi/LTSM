# backend/config.py
from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    PROJECT_NAME: str = "SLM Forge"
    VERSION: str = "2.0.0"

    # Database
    DATABASE_URL: str = "sqlite:///./slm_forge.db"

    # Ollama - unified model config
    OLLAMA_HOST: str = "http://localhost:11434"
    DEFAULT_LLM_MODEL: str = "qwen2.5:7b"   # FIX: unified to qwen2.5:7b

    # ChromaDB
    CHROMA_HOST: str = "chromadb"
    CHROMA_PORT: int = 8000

    # Neo4j
    NEO4J_URI: str = "bolt://neo4j:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"

    # Training
    MAX_SEQ_LENGTH: int = 2048
    TRAINING_OUTPUT_DIR: str = "./models"

    class Config:
        env_file = ".env"


settings = Settings()
