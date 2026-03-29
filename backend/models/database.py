# backend/models/database.py
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, JSON, Float, ForeignKey, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime

Base = declarative_base()


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    description = Column(Text)
    topic = Column(Text)          # fully dynamic: user defines their domain
    domain_type = Column(String, default="general")  # NEW: pentest, medical, legal, etc.
    status = Column(String, default="idle")
    progress = Column(Float, default=0.0)
    current_stage = Column(String, default="")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Model configurations
    llm_model = Column(String, default="qwen2.5:7b")
    slm_model = Column(String, default="unsloth/Llama-3.2-1B-Instruct")
    custom_slm_path = Column(String, nullable=True)

    # System prompt - fully dynamic per project
    system_prompt = Column(Text, nullable=True)

    # Relationships
    urls = relationship("URLSource", back_populates="project", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="project", cascade="all, delete-orphan")
    chat_sessions = relationship("ChatSession", back_populates="project")


class URLSource(Base):
    __tablename__ = "url_sources"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))
    url = Column(String)
    title = Column(String, nullable=True)
    status = Column(String, default="pending")
    is_suggested = Column(Boolean, default=False)
    priority = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    project = relationship("Project", back_populates="urls")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))
    source_url = Column(String)
    content = Column(Text)
    cleaned_content = Column(Text)
    validation_score = Column(Float, nullable=True)
    metadata_json = Column(JSON, default={})
    is_duplicate = Column(Boolean, default=False)
    keep = Column(Boolean, default=True)   # FIX: was missing, caused training to silently drop all docs
    created_at = Column(DateTime, default=datetime.utcnow)

    project = relationship("Project", back_populates="documents")


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))
    session_id = Column(String, unique=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    project = relationship("Project", back_populates="chat_sessions")
    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"))
    role = Column(String)
    content = Column(Text)
    sources = Column(JSON, default=[])
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("ChatSession", back_populates="messages")


# Database setup
from backend.config import settings

engine = create_engine(settings.DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)
