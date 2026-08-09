from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class SafetyEvalRequest(BaseModel):
    input_text: str = Field(..., description="User prompt or input text")
    actual_output: str = Field(..., description="LLM response to evaluate")
    context: Optional[List[str]] = Field(default=None, description="Reference context for hallucination check")


class RAGEvalRequest(BaseModel):
    query: str = Field(..., description="User query")
    response: str = Field(..., description="Generated RAG response")
    retrieved_contexts: List[str] = Field(..., description="Chunks fetched from vector search")


class FullEvalRequest(BaseModel):
    query: str = Field(..., description="User query or prompt")
    response: str = Field(..., description="Model generated response")
    retrieved_contexts: Optional[List[str]] = Field(default=[], description="Contexts for RAG evaluation")


class EvalResponse(BaseModel):
    status: str
    safety_metrics: Optional[Dict[str, Any]] = None
    rag_metrics: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)