import os
import glob
import logging
from qdrant_client import QdrantClient
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

def main():
    # Use local file-based Qdrant for this project to keep it simple and self-contained
    db_path = os.path.join(os.path.dirname(__file__), "..", "qdrant_data")
    client = QdrantClient(path=db_path)
    
    collection_name = "rag_collection"
    
    # FastEmbed integration automatically handles the embedding pipeline.
    # Dense embeddings model
    client.set_model("BAAI/bge-small-en-v1.5")
    # Sparse embeddings model for hybrid search
    client.set_sparse_model("Qdrant/bm25")
    
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    files = glob.glob(os.path.join(data_dir, "*.txt"))
    
    docs = []
    metadata = []
    for f in files:
        with open(f, "r") as file:
            content = file.read()
            # Basic chunking by paragraph
            paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 20]
            for p in paragraphs:
                docs.append(p)
                metadata.append({"source": os.path.basename(f)})
                
    if docs:
        logger.info(f"Ingesting {len(docs)} chunks into {collection_name}...")
        client.add(
            collection_name=collection_name,
            documents=docs,
            metadata=metadata
        )
        logger.info("Ingestion complete.")
    else:
        logger.warning("No documents found in 'data/' directory. Please add some .txt files.")

if __name__ == "__main__":
    main()
