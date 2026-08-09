import os
from typing import AsyncGenerator
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, JSON
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from dotenv import load_dotenv

load_dotenv(override=True)

# Async PostgreSQL connection string from environment
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    "postgresql+asyncpg://postgres:12345@localhost:5432/llm_eval_db"
)

engine = create_async_engine(DATABASE_URL, echo=False, pool_size=10, max_overflow=20)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


# ORM Model for persisting evaluation runs
class EvaluationLog(Base):
    __tablename__ = "evaluation_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    query = Column(String, nullable=False)
    response = Column(String, nullable=False)
    
    # Safety Metrics
    toxicity_score = Column(Float, nullable=True)
    bias_score = Column(Float, nullable=True)
    hallucination_score = Column(Float, nullable=True)
    safety_passed = Column(Boolean, nullable=True)
    
    # RAG Metrics
    faithfulness_score = Column(Float, nullable=True)
    relevancy_score = Column(Float, nullable=True)
    rag_passed = Column(Boolean, nullable=True)
    
    # Raw JSON storage for complete debug payloads
    raw_payload = Column(JSON, nullable=True)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise