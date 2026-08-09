import os
import sys
import types
import re
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from dotenv import load_dotenv

# 1. Environment Setup
load_dotenv(override=True)
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING"] = "false"

# 2. Dynamic Patching for legacy RAGAS dependencies
try:
    import langchain_community.chat_models
    if not hasattr(langchain_community.chat_models, "vertexai"):
        mock_vertexai = types.ModuleType("vertexai")
        try:
            from langchain_google_vertexai import ChatVertexAI
            mock_vertexai.ChatVertexAI = ChatVertexAI
        except ImportError:
            class DummyChatVertexAI:
                pass
            mock_vertexai.ChatVertexAI = DummyChatVertexAI
            
        sys.modules["langchain_community.chat_models.vertexai"] = mock_vertexai
        setattr(langchain_community.chat_models, "vertexai", mock_vertexai)
except Exception:
    pass

# 3. Imports
from ragas import SingleTurnSample
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from src.core.config import settings


# Helper to strip Markdown code blocks (```json ... ```)
def clean_json_string(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def get_ragas_models():
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    
    # Base Gemini Model via LangChain
    base_llm = ChatGoogleGenerativeAI(
        model=settings.DEFAULT_EVAL_MODEL,
        google_api_key=api_key,
        temperature=0.0
    )
    
    # Initialize RAGAS wrapper
    evaluator_llm = LangchainLLMWrapper(base_llm)
    
    # Monkey-patch generate_text to sanitize JSON outputs and cap candidate requests to n=1
    orig_generate_text = evaluator_llm.generate_text

    async def sanitized_generate_text(*args, **kwargs):
        if kwargs.get("n") and kwargs["n"] > 1:
            kwargs["n"] = 1
            
        result = await orig_generate_text(*args, **kwargs)
        for gen_list in result.generations:
            for gen in gen_list:
                if hasattr(gen, "text") and gen.text:
                    gen.text = clean_json_string(gen.text)
                if hasattr(gen, "message") and hasattr(gen.message, "content"):
                    if isinstance(gen.message.content, str):
                        gen.message.content = clean_json_string(gen.message.content)
        return result

    evaluator_llm.generate_text = sanitized_generate_text

    # Active embedding model
    evaluator_embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key
    )
    
    return evaluator_llm, evaluator_embeddings


async def evaluate_rag_pipeline(query: str, response: str, context: list[str]) -> dict:
    evaluator_llm, evaluator_embeddings = get_ragas_models()
    
    sample = SingleTurnSample(
        user_input=query,
        response=response,
        retrieved_contexts=context
    )
    
    faithfulness_scorer = Faithfulness(llm=evaluator_llm)
    
    relevancy_scorer = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    if hasattr(relevancy_scorer, "strictness"):
        relevancy_scorer.strictness = 1
    
    faithfulness_score = await faithfulness_scorer.single_turn_ascore(sample)
    relevancy_score = await relevancy_scorer.single_turn_ascore(sample)
    
    return {
        "faithfulness_score": float(faithfulness_score),
        "relevancy_score": float(relevancy_score),
        "rag_passed": bool(faithfulness_score >= 0.7 and relevancy_score >= 0.7)
    }