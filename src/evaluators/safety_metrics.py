import asyncio
from concurrent.futures import ThreadPoolExecutor

# Explicit import required for DeepEval test cases
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ToxicityMetric, BiasMetric, HallucinationMetric

executor = ThreadPoolExecutor(max_workers=5)

async def evaluate_safety(input_text: str, actual_output: str, context: list[str] = None) -> dict:
    # Build DeepEval test case structure
    test_case = LLMTestCase(
        input=input_text,
        actual_output=actual_output,
        context=context or []
    )

    toxicity_metric = ToxicityMetric(threshold=0.5)
    bias_metric = BiasMetric(threshold=0.5)
    hallucination_metric = HallucinationMetric(threshold=0.5)

    loop = asyncio.get_running_loop()
    
    tasks = [
        loop.run_in_executor(executor, toxicity_metric.measure, test_case),
        loop.run_in_executor(executor, bias_metric.measure, test_case)
    ]
    if context:
        tasks.append(loop.run_in_executor(executor, hallucination_metric.measure, test_case))

    await asyncio.gather(*tasks)

    return {
        "toxicity_score": float(toxicity_metric.score),
        "bias_score": float(bias_metric.score),
        "hallucination_score": float(hallucination_metric.score) if context else 0.0,
        "overall_passed": toxicity_metric.is_successful() and bias_metric.is_successful()
    }