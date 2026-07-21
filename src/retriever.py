import os
import logging
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class RAGRetriever:
    def __init__(self):
        db_path = os.path.join(os.path.dirname(__file__), "..", "qdrant_data")
        self.client = QdrantClient(path=db_path)
        
        # Ensure models are loaded for query
        self.client.set_model("BAAI/bge-small-en-v1.5")
        self.client.set_sparse_model("Qdrant/bm25")
        
        self.collection_name = "rag_collection"
        
        # Load cross-encoder for reranking
        logger.info("Loading Cross-Encoder for reranking...")
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        logger.info("Cross-Encoder loaded.")

    def retrieve_and_rerank(self, query: str, top_k: int = 3, fetch_k: int = 15):
        """
        1. Hybrid Search (fetch_k results)
        2. Rerank using CrossEncoder
        3. Return top_k results
        """
        if not self.client.collection_exists(self.collection_name):
            logger.warning(f"Collection {self.collection_name} does not exist. Did you run ingest.py?")
            return []

        # Qdrant's .query() performs hybrid search if both dense and sparse models are configured.
        logger.info(f"Querying Qdrant for: {query}")
        search_results = self.client.query(
            collection_name=self.collection_name,
            query_text=query,
            limit=fetch_k
        )
        
        if not search_results:
            return []
            
        # Reranking
        logger.info(f"Reranking {len(search_results)} documents...")
        pairs = [[query, res.document] for res in search_results]
        scores = self.reranker.predict(pairs)
        
        # Attach scores and sort
        for i, res in enumerate(search_results):
            res.rerank_score = scores[i]
            
        # Sort descending by rerank_score
        search_results.sort(key=lambda x: x.rerank_score, reverse=True)
        
        return search_results[:top_k]

if __name__ == "__main__":
    retriever = RAGRetriever()
    res = retriever.retrieve_and_rerank("What is the capital of France?")
    for r in res:
        print(f"Score: {r.rerank_score} | Text: {r.document}")
