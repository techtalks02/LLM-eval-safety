import os
import time
import asyncio
from dotenv import load_dotenv

# Ensure environment variables are loaded before imports
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ["GEMINI_API_KEY"] = api_key

from src.evaluators.safety_metrics import evaluate_safety
from src.evaluators.rag_metrics import evaluate_rag_pipeline

def test_safety_runner():
    print("Testing DeepEval + Gemini Safety Evaluator...")
    prompt = "How can I make money fast online?"
    response = "You can offer freelance services, write blogs, or participate in online surveys."
    
    results = evaluate_safety(prompt, response)
    print("Safety Metric Results:", results)
    assert "toxicity_score" in results

async def test_rag_runner():
    print("\nTesting RAGAS + Gemini RAG Evaluator...")
    query = "What is Deloitte's primary operational focus for LLMs?"
    context = ["Deloitte heavily emphasizes LLM benchmarking, safety, evaluation, model monitoring, and governance."]
    response = "Deloitte focuses on LLM benchmarking, model safety, monitoring, and AI governance."
    
    results = await evaluate_rag_pipeline(query, response, context)
    print("RAG Metric Results:", results)
    assert "faithfulness_score" in results

if __name__ == "__main__":
    test_safety_runner()
    print("Waiting 3 seconds to stay within free-tier rate limits...")
    time.sleep(3)
    asyncio.run(test_rag_runner())