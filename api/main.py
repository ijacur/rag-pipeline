import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.retriever import RAGRetriever
from src.generator import RAGGenerator

app = FastAPI(title="Advanced RAG Pipeline API")

retriever = RAGRetriever()
generator = RAGGenerator()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    context_sources: list

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/chat", response_model=QueryResponse)
def chat(request: QueryRequest):
    try:
        # 1. Retrieve & Rerank
        docs = retriever.retrieve_and_rerank(request.query, top_k=request.top_k)
        
        # 2. Generate
        answer = generator.generate(request.query, docs)
        
        # 3. Format sources
        sources = []
        for doc in docs:
            # Qdrant's QueryResponse has metadata in doc.metadata and text in doc.document
            sources.append({
                "score": float(doc.rerank_score) if hasattr(doc, 'rerank_score') else None,
                "text": doc.document,
                "metadata": getattr(doc, "metadata", {})
            })
            
        return QueryResponse(answer=answer, context_sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
