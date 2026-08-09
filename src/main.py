from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router as eval_router
from src.core.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Auto-create table schema on startup
    await init_db()
    yield


app = FastAPI(
    title="LLM Evaluation & AI Safety Platform",
    version="1.0.0",
    description="Enterprise API for Safety Benchmarking and RAG Metrics with Gemini",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(eval_router)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "llm-eval-safety-platform"}