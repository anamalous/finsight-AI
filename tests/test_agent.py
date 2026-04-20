import os
import sys
sys.path.append('e:/projects/finsightai/')

import time
from datetime import datetime
import json
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from eval_config import groq_judge
from src.agent import get_agent 

def run_hardened_eval(query):
    faith_metric = FaithfulnessMetric(threshold=0.7, model=groq_judge)
    relevancy_metric = AnswerRelevancyMetric(threshold=0.7, model=groq_judge)
    # Precision requires 'expected_output' to be perfect
    
    start_time = time.time()
    response = get_agent().chat(query)
    latency_ms = int((time.time() - start_time) * 1000) # latency track
    
    retrieval_context = [node.get_content() for node in response.source_nodes]
    source_file_names = list(set([node.metadata.get('file_name', 'unknown') for node in response.source_nodes]))
    
    test_case = LLMTestCase(
        input=query,
        actual_output=response.response,
        retrieval_context=retrieval_context # retrieved chunks
    )
    
    faith_metric.measure(test_case)
    relevancy_metric.measure(test_case)
    overall_score = (faith_metric.score + relevancy_metric.score) / 2
    
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "meta": {
            "model": "llama-3.1-70b-groq",
            "temperature": 0.0,
            "version": "v1.2-day5-hardened"
        },
        "metrics": {
            "faithfulness": float(faith_metric.score),
            "answer_relevancy": float(relevancy_metric.score),
            "contextual_precision": 0.0,
            "overall_score": float(overall_score)
        },
        "details": {
            "query": query,
            "response":response.response,
            "retrieved_sources": source_file_names,
            "hallucination_detected": faith_metric.score < 1.0,
            "latency_ms": latency_ms,
            "reasoning": faith_metric.reason
        }
    }
    
    os.makedirs("logs", exist_ok=True)
    log_file = "logs/eval_results.json"
    data = []
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    
    data.append(log_entry)
    
    with open(log_file, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"🚀 Eval Logged! Overall Score: {overall_score:.2f} | Latency: {latency_ms}ms")

if __name__ == "__main__":
    run_hardened_eval("Compare the 2025 revenue of Apple and NVIDIA.")