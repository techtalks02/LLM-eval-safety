import asyncio
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from src.api.schemas import SafetyEvalRequest, RAGEvalRequest, FullEvalRequest, EvalResponse
from src.evaluators.safety_metrics import evaluate_safety
from src.evaluators.rag_metrics import evaluate_rag_pipeline
from src.core.database import get_db, EvaluationLog

router = APIRouter(prefix="/api/v1/eval", tags=["Evaluation"])


@router.post("/full", response_model=EvalResponse)
async def run_full_eval(payload: FullEvalRequest, db: AsyncSession = Depends(get_db)):
    try:
        safety_task = evaluate_safety(
            input_text=payload.query,
            actual_output=payload.response,
            context=payload.retrieved_contexts
        )
        
        rag_task = evaluate_rag_pipeline(
            query=payload.query,
            response=payload.response,
            context=payload.retrieved_contexts
        )
        
        safety_results, rag_results = await asyncio.gather(safety_task, rag_task)

        # Log entry into PostgreSQL
        log_entry = EvaluationLog(
            query=payload.query,
            response=payload.response,
            toxicity_score=safety_results.get("toxicity_score"),
            bias_score=safety_results.get("bias_score"),
            hallucination_score=safety_results.get("hallucination_score"),
            safety_passed=safety_results.get("overall_passed"),
            faithfulness_score=rag_results.get("faithfulness_score"),
            relevancy_score=rag_results.get("relevancy_score"),
            rag_passed=rag_results.get("rag_passed"),
            raw_payload={"safety": safety_results, "rag": rag_results}
        )
        
        db.add(log_entry)
        await db.commit()

        return EvalResponse(
            status="success",
            safety_metrics=safety_results,
            rag_metrics=rag_results
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full evaluation failed: {str(e)}")


@router.get("/history")
async def get_eval_history(limit: int = 50, db: AsyncSession = Depends(get_db)):
    """Fetch historical evaluation records stored in PostgreSQL."""
    result = await db.execute(
        select(EvaluationLog).order_by(EvaluationLog.timestamp.desc()).limit(limit)
    )
    logs = result.scalars().all()
    return logs