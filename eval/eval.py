import json
import os
import sys
import logging
from google import genai
from google.genai import types

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.retriever import RAGRetriever
from src.generator import RAGGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate_faithfulness(question, context, answer, client):
    """Uses LLM to judge if the answer is faithful to the retrieved context."""
    prompt = f"""
    Given the following question, context, and answer, evaluate if the answer is completely faithful to the context and does not hallucinate.
    Reply with ONLY "1" if it is faithful, and "0" if it is not.
    
    Question: {question}
    Context: {context}
    Answer: {answer}
    """
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        return int(response.text.strip())
    except:
        return 0

def run_eval():
    dataset_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    with open(dataset_path, "r") as f:
        dataset = json.load(f)
        
    retriever = RAGRetriever()
    generator = RAGGenerator()
    
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    
    results = []
    faithfulness_score = 0
    
    logger.info(f"Running evaluation on {len(dataset)} examples...")
    
    for item in dataset:
        q = item["question"]
        docs = retriever.retrieve_and_rerank(q, top_k=2)
        context_str = "\n".join([d.document for d in docs])
        
        answer = generator.generate(q, docs)
        
        # Evaluate
        is_faithful = evaluate_faithfulness(q, context_str, answer, client)
        faithfulness_score += is_faithful
        
        results.append({
            "question": q,
            "generated_answer": answer,
            "is_faithful": is_faithful
        })
        logger.info(f"Q: {q}")
        logger.info(f"Faithful: {bool(is_faithful)}\n")
        
    avg_faithfulness = faithfulness_score / len(dataset)
    logger.info(f"=== EVALUATION RESULTS ===")
    logger.info(f"Average Faithfulness Score: {avg_faithfulness * 100:.2f}%")

if __name__ == "__main__":
    run_eval()
