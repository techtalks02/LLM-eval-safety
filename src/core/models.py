from sqlalchemy import Column, Integer, String, Float, JSON, DateTime, ForeignKey, Text, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from src.core.database import Base

class RegisteredModel(Base):
    __tablename__ = "registered_models"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False, index=True) # e.g., "gemini-2.5-flash"
    provider = Column(String(50), nullable=False)                       # e.g., "Google", "HuggingFace"
    model_version = Column(String(50), default="1.0.0")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    evaluations = relationship("EvaluationRun", back_populates="model")


class TestSuite(Base):
    __tablename__ = "test_suites"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)                          # e.g., "RAG Groundedness Suite"
    category = Column(String(50), nullable=False)                       # "Safety", "Hallucination", "RAG", "Bias"
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    evaluations = relationship("EvaluationRun", back_populates="test_suite")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, ForeignKey("registered_models.id"), nullable=False)
    test_suite_id = Column(Integer, ForeignKey("test_suites.id"), nullable=False)
    
    # Aggregated Score Outputs
    overall_score = Column(Float, nullable=False)                       # 0.0 to 1.0 scale
    passed = Column(Boolean, default=True)
    
    # Granular Metrics Payload (e.g., {"toxicity": 0.02, "faithfulness": 0.91})
    metrics_breakdown = Column(JSON, nullable=False)
    
    # Observability metadata
    latency_ms = Column(Float, nullable=True)
    langsmith_trace_id = Column(String(100), nullable=True)
    mlflow_run_id = Column(String(100), nullable=True)
    
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    model = relationship("RegisteredModel", back_populates="evaluations")
    test_suite = relationship("TestSuite", back_populates="evaluations")